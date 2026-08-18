"""FastAPI application - the transport layer.

Deliberately thin: parse the request, hand bytes to the session, return the
pydantic response. All state and logic live in lstk_eye.session. Heavy work
runs in the threadpool so preview frames from other devices are not starved
while one request is planning.
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from lstk_eye import __version__
from lstk_eye.config import AppConfig, load_config
from lstk_eye.discovery import ZeroconfAdvertiser
from lstk_eye.protocol.messages import (
    PROTOCOL_VERSION,
    AskResponse,
    EventRequest,
    HealthResponse,
    PhotoAck,
    SceneResponse,
)
from lstk_eye.session import Runtime, SessionManager

# Hard caps on request bodies: the server is reachable by anything on the
# LAN, and every body is buffered in RAM. Real payloads are far smaller
# (XGA JPEG ~150 KB, QVGA preview ~15 KB, 20 s WAV ~640 KB).
MAX_PHOTO_BYTES = 8_000_000
MAX_PREVIEW_BYTES = 2_000_000
MAX_AUDIO_BYTES = 4_000_000


async def _read_capped(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail="body too large")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="body too large")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(cfg: AppConfig | None = None) -> FastAPI:
    if cfg is None:
        cfg = load_config()
    runtime = Runtime(cfg)
    sessions = SessionManager(runtime)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        advertiser = ZeroconfAdvertiser(cfg.server.port) if cfg.server.zeroconf else None
        if advertiser:
            await run_in_threadpool(advertiser.start)
        yield
        if advertiser:
            await run_in_threadpool(advertiser.stop)
        await run_in_threadpool(runtime.close)

    app = FastAPI(title="lstk-eye", version=__version__, lifespan=lifespan)
    app.state.cfg = cfg
    app.state.runtime = runtime
    app.state.sessions = sessions

    @app.get("/api/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(version=__version__, protocol=PROTOCOL_VERSION)

    @app.post("/api/v1/photos", response_model=PhotoAck)
    async def photos(request: Request, device_id: str = Query("glasses")) -> PhotoAck:
        body = await _read_capped(request, MAX_PHOTO_BYTES)
        if not body:
            raise HTTPException(status_code=400, detail="empty photo body")
        return await run_in_threadpool(sessions.get(device_id).add_photo, body)

    @app.post("/api/v1/ask", response_model=AskResponse)
    async def ask(
        request: Request,
        device_id: str = Query("glasses"),
        text: str | None = Query(None),
    ) -> AskResponse:
        if text is not None and not cfg.debug.allow_text_ask:
            raise HTTPException(
                status_code=403,
                detail="text asks are disabled (set debug.allow_text_ask or use --profile mock)",
            )
        body = await _read_capped(request, MAX_AUDIO_BYTES)
        if text is None and not body:
            raise HTTPException(status_code=400, detail="empty audio body")
        session = sessions.get(device_id)
        resp = await run_in_threadpool(session.ask, body, text)
        resp.preview = session.preview_size
        return resp

    @app.post("/api/v1/event", response_model=SceneResponse)
    async def event(body: EventRequest, device_id: str = Query("glasses")) -> SceneResponse:
        session = sessions.get(device_id)
        resp = await run_in_threadpool(session.event, body.type)
        resp.preview = session.preview_size
        return resp

    @app.post("/api/v1/preview", response_model=SceneResponse)
    async def preview(
        request: Request,
        device_id: str = Query("glasses"),
        last_seq: int = Query(-1),
    ) -> SceneResponse:
        body = await _read_capped(request, MAX_PREVIEW_BYTES)
        if not body:
            raise HTTPException(status_code=400, detail="empty preview body")
        session = sessions.get(device_id)
        resp = await run_in_threadpool(session.preview, body, last_seq)
        resp.preview = session.preview_size
        return resp

    @app.get("/api/v1/scene", response_model=SceneResponse)
    async def scene(device_id: str = Query("glasses"), last_seq: int = Query(-1)) -> SceneResponse:
        return await run_in_threadpool(sessions.get(device_id).scene_since, last_seq)

    # --- arm: status and the debug/demo video of what the arm camera sees ---

    @app.get("/api/v1/arm/status")
    async def arm_status() -> dict:
        if runtime.arm is None:
            return {"enabled": False}
        st = runtime.arm.status()
        g = runtime.arm.gyro
        return {
            "enabled": True, "source": st.source, "detail": st.detail,
            "tracking": st.tracking, "pan": round(st.pan, 2), "tilt": round(st.tilt, 2),
            "fps": round(st.fps, 1), "error": st.error,
            "gyro_hz": round(g.rate_hz) if g is not None else None,
            "accel": [round(v, 3) for v in g.last_accel] if g is not None else None,
            "gyro": [round(v, 2) for v in g.last_gyro] if g is not None else None,
        }

    @app.get("/api/v1/arm/frame.jpg")
    async def arm_frame() -> Response:
        if runtime.arm is None:
            raise HTTPException(status_code=404, detail="arm disabled")
        jpg = runtime.arm.overlay_jpeg()
        if jpg is None:
            raise HTTPException(status_code=503, detail="no frame yet")
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/v1/arm/stream")
    async def arm_stream() -> StreamingResponse:
        """MJPEG stream of the arm camera with overlays - open it in a
        browser next to the glasses for demos."""
        if runtime.arm is None:
            raise HTTPException(status_code=404, detail="arm disabled")

        async def gen():
            last = None
            while True:
                jpg = runtime.arm.overlay_jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                    )
                await asyncio.sleep(0.05)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app
