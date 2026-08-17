"""Command-line interface: serve, simulate, demo, doctor."""

import json
import os
import shutil
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from lstk_eye import __version__
from lstk_eye.config import AppConfig, load_config

app = typer.Typer(help="lstk-eye: HUD glasses server and tools", no_args_is_help=True)
console = Console()

ProfileOpt = typer.Option(None, "--profile", help="Config profile: real or mock")
ConfigOpt = typer.Option(None, "--config", help="Path to a TOML config file")


def _load(config: Path | None, profile: str | None, **overrides) -> AppConfig:
    return load_config(config, profile=profile, **overrides)


@app.command()
def serve(
    profile: str | None = ProfileOpt,
    config: Path | None = ConfigOpt,
    host: str | None = typer.Option(None, help="Bind address (default from config)"),
    port: int | None = typer.Option(None, help="Port (default from config)"),
):
    """Run the glasses server."""
    import logging

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Every serve run also writes a session log under runs/logs/ - the replay
    # record for debugging field tests (questions, plans, events, calibration).
    log_dir = Path("runs") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    session_log = log_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.log"
    handler = logging.FileHandler(session_log, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(handler)
    logging.getLogger("uvicorn.access").addHandler(handler)

    from lstk_eye.server import create_app

    cfg = _load(config, profile)
    if host or port:
        cfg = cfg.model_copy(
            update={
                "server": cfg.server.model_copy(
                    update={k: v for k, v in {"host": host, "port": port}.items() if v}
                )
            }
        )
    console.print(f"[bold]lstk-eye[/] v{__version__}  profile=[cyan]{cfg.profile}[/]")
    console.print(
        f"backends: stt=[cyan]{cfg.stt.backend}[/] segmenter=[cyan]{cfg.segmenter.backend}[/] "
        f"planner=[cyan]{cfg.planner.backend}[/] ({cfg.planner.model or 'default'})"
    )
    console.print(f"listening on http://{cfg.server.host}:{cfg.server.port}")
    uvicorn.run(create_app(cfg), host=cfg.server.host, port=cfg.server.port, log_level="info")


@app.command()
def simulate(
    ask: str = typer.Option("how do I check battery voltage", help="Question to send"),
    image: Path | None = typer.Option(None, help="Photo to capture (default: synthetic scene)"),
    server: str = typer.Option("http://127.0.0.1:8321", help="Server base URL"),
    out: Path | None = typer.Option(None, help="Output dir for rendered frames"),
):
    """Play the role of the glasses against a running server: capture, ask,
    step through slides, render every scene to PNG."""
    import cv2

    from lstk_eye.simulator import SimulatedGlasses, run_scenario
    from lstk_eye.testimage import make_test_image

    if image is not None:
        frame = cv2.imread(str(image))
        if frame is None:
            console.print(f"[red]cannot read image: {image}[/]")
            raise typer.Exit(1)
    else:
        frame = make_test_image()

    out_dir = out or Path("runs") / f"sim_{time.strftime('%Y%m%d_%H%M%S')}"
    glasses = SimulatedGlasses(base_url=server)
    try:
        glasses.health()
    except Exception as e:
        console.print(f"[red]server not reachable at {server}[/]: {e}")
        console.print("start it with: uv run lstk-eye serve --profile mock")
        raise typer.Exit(1) from None
    frames = run_scenario(glasses, frame, ask, out_dir)
    console.print(f"[green]{len(frames)} frames rendered to {out_dir}[/]")


@app.command()
def demo(
    question: str = typer.Argument(..., help="Question about the image"),
    image: Path | None = typer.Option(None, help="Input photo (default: synthetic scene)"),
    profile: str | None = ProfileOpt,
    config: Path | None = ConfigOpt,
    out: Path | None = typer.Option(None, help="Output directory"),
):
    """Run the Set-of-Marks pipeline standalone on one image - no server, no
    device: segmentation -> marks overlay -> plan -> annotated result."""
    import dataclasses

    import cv2

    from lstk_eye.pipeline import factories
    from lstk_eye.pipeline.marks import draw_slides, encode_png, overlay_marks
    from lstk_eye.pipeline.types import Slide
    from lstk_eye.testimage import make_test_image

    cfg = _load(config, profile)
    if image is not None:
        frame = cv2.imread(str(image))
        if frame is None:
            console.print(f"[red]cannot read image: {image}[/]")
            raise typer.Exit(1)
    else:
        frame = make_test_image()

    out_dir = out or Path("runs") / f"demo_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"segmenting with [cyan]{cfg.segmenter.backend}[/]...")
    segmenter = factories.create_segmenter(cfg)
    masks = segmenter.segment(frame)
    console.print(f"  {len(masks)} regions")
    marked = overlay_marks(frame, masks)
    (out_dir / "marked.png").write_bytes(encode_png(marked))

    console.print(f"planning with [cyan]{cfg.planner.backend}[/] ({cfg.planner.model or 'default'})...")
    planner = factories.create_planner(cfg)
    plan = planner.plan(encode_png(marked), question, masks)

    by_id = {m.mark_id: m for m in masks}
    slides = [
        Slide(
            index=i,
            total=len(plan.steps),
            label=s.label,
            anchor=by_id[s.mark_id].centroid if s.mark_id in by_id else None,
            mark_id=s.mark_id if s.mark_id in by_id else None,
        )
        for i, s in enumerate(plan.steps)
    ]
    annotated = draw_slides(frame, slides)
    (out_dir / "slides.png").write_bytes(encode_png(annotated))
    (out_dir / "plan.json").write_text(
        json.dumps(dataclasses.asdict(plan), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for s in slides:
        target = f"mark {s.mark_id}" if s.mark_id is not None else "no anchor"
        console.print(f"  [bold]{s.index + 1}/{s.total}[/] {s.label}  [dim]({target})[/]")
    console.print(f"[green]outputs in {out_dir}[/]: marked.png, slides.png, plan.json")


@app.command()
def target(
    out: Path = typer.Option(Path("calibration_target.png"), help="Output PNG path"),
    size: int = typer.Option(900, help="Marker size in pixels (plus quiet zone)"),
):
    """Generate the calibration target - show it fullscreen on a phone or
    monitor, then say "calibrate" to the glasses and follow the crosshairs."""
    from lstk_eye.pipeline.fiducial import generate_target

    path = generate_target(out, size=size)
    console.print(f"[green]calibration target written to {path}[/]")
    console.print("display it on a screen, then say 'calibrate' to the glasses")


arm_app = typer.Typer(help="Robot arm tools: probe hardware, find signs, relax servos")
app.add_typer(arm_app, name="arm")


@arm_app.command("probe")
def arm_probe(
    config: Path | None = ConfigOpt,
    cameras: bool = typer.Option(True, help="List OpenCV camera indices that deliver frames"),
    wiggle: bool = typer.Option(
        False, help="Move pan/tilt a few degrees each way and report which way the image shifts"
    ),
):
    """Ping the servo bus, read joint angles, list cameras. With --wiggle,
    measure pan_sign/tilt_sign for the config from actual image motion."""
    from lstk_eye.arm.bus import FeetechArm

    cfg = _load(config, None)
    if cfg.arm.backend != "feetech":
        typer.echo("arm.backend is not 'feetech' - set [arm] in the config first")
    if cameras:
        import cv2

        typer.echo("cameras:")
        for i in range(4):
            cap = cv2.VideoCapture(i)
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                snap = Path(f"/tmp/lstk-cam-{i}.jpg")
                cv2.imwrite(str(snap), frame)
                typer.echo(f"  index {i}: {frame.shape[1]}x{frame.shape[0]}  snapshot -> {snap}")
    if not cfg.arm.port:
        typer.echo("arm.port not set - skipping servo probe")
        raise typer.Exit(0)
    bus = FeetechArm(cfg.arm.port, cfg.arm.calibration_path, cfg.arm.baudrate)
    pos = bus.read_positions()
    health = bus.health()
    typer.echo("joints (deg):")
    for j, deg in pos.items():
        lo, hi = bus.limits(j)
        typer.echo(
            f"  {j:14s} {deg:8.1f}   range [{lo:.0f}, {hi:.0f}]   "
            f"{health[j]['volt']:.1f} V  {health[j]['temp_c']:.0f} C"
        )
    if wiggle:
        _wiggle(bus, cfg)
    bus.close()


def _wiggle(bus, cfg) -> None:
    """Empirical sign check: step a joint, measure the mean optical-flow
    shift of the arm camera, print the sign to put in the config."""
    import time

    import cv2
    import numpy as np

    from lstk_eye.arm.bus import glide
    from lstk_eye.arm.camera import Cv2Camera

    cam = Cv2Camera(cfg.arm.camera_index, cfg.arm.camera_width, cfg.arm.camera_height)
    bus.configure(cfg.arm.servo_acceleration, cfg.arm.servo_p, cfg.arm.servo_d, cfg.arm.servo_i, (cfg.arm.pan_joint, cfg.arm.tilt_joint))
    bus.set_torque(True)
    start = bus.read_positions()
    bus.write_goals(dict(start))
    if cfg.arm.ready_pose:
        # Wiggle from the aiming stance, not from wherever the arm sleeps
        # (a folded wrist has no room to swing).
        typer.echo("rising to ready pose...")
        glide(bus, cfg.arm.ready_pose, seconds=cfg.arm.stance_s)
    time.sleep(0.5)
    rest = bus.read_positions()

    def shift_for(joint: str, delta: float) -> tuple[float, float]:
        f0 = cv2.cvtColor(cam.latest()[0], cv2.COLOR_BGR2GRAY)
        bus.write_goals({joint: rest[joint] + delta})
        time.sleep(0.8)
        f1 = cv2.cvtColor(cam.latest()[0], cv2.COLOR_BGR2GRAY)
        bus.write_goals({joint: rest[joint]})
        time.sleep(0.8)
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(f0), np.float32(f1))
        return dx, dy

    for joint, axis in ((cfg.arm.pan_joint, "pan"), (cfg.arm.tilt_joint, "tilt")):
        dx, dy = shift_for(joint, 6.0)
        # A positive joint step that shifts the image content LEFT (dx<0)
        # means the camera turned right: a target on the right needs a
        # positive step -> sign +1. Same logic vertically (dy<0 = camera up).
        comp = dx if axis == "pan" else dy
        sign = 1.0 if comp < 0 else -1.0
        typer.echo(f"{axis}: +6 deg on {joint} shifted image by ({dx:.1f}, {dy:.1f}) px -> {axis}_sign = {sign:+.0f}")
    cam.close()
    if cfg.arm.sleep_pose:
        typer.echo("parking...")
        glide(bus, cfg.arm.sleep_pose, seconds=cfg.arm.stance_s)
        time.sleep(0.3)
    bus.set_torque(False)


@arm_app.command("relax")
def arm_relax(config: Path | None = ConfigOpt):
    """Disable torque so the arm can be posed by hand (it will sag - hold it)."""
    from lstk_eye.arm.bus import FeetechArm

    cfg = _load(config, None)
    bus = FeetechArm(cfg.arm.port, cfg.arm.calibration_path, cfg.arm.baudrate)
    bus.set_torque(False)
    bus.close()
    typer.echo("torque off")


@arm_app.command("pose")
def arm_pose(
    config: Path | None = ConfigOpt,
    seconds: int = typer.Option(10, help="How long the servos stay limp for hand-posing"),
):
    """Torque off for a few seconds so you can pose the arm by hand (support
    it - it sags), then torque on and hold that pose. Start the server after
    this: the pose it finds is the aim rest pose."""
    import time

    from lstk_eye.arm.bus import FeetechArm

    cfg = _load(config, None)
    bus = FeetechArm(cfg.arm.port, cfg.arm.calibration_path, cfg.arm.baudrate)
    bus.set_torque(False)
    for left in range(seconds, 0, -1):
        typer.echo(f"  pose the arm... torque on in {left}s")
        time.sleep(1)
    pos = bus.read_positions()
    bus.set_torque(True)
    bus.write_goals(pos)
    bus.close()
    typer.echo("holding: " + ", ".join(f"{j}={v:.0f}" for j, v in pos.items()))


@arm_app.command("hold")
def arm_hold(config: Path | None = ConfigOpt):
    """Enable torque at the current pose (the pose the server will treat as rest)."""
    from lstk_eye.arm.bus import FeetechArm

    cfg = _load(config, None)
    bus = FeetechArm(cfg.arm.port, cfg.arm.calibration_path, cfg.arm.baudrate)
    pos = bus.read_positions()
    bus.set_torque(True)
    bus.write_goals(pos)
    bus.close()
    typer.echo("holding: " + ", ".join(f"{j}={v:.0f}" for j, v in pos.items()))


@app.command()
def doctor(
    profile: str | None = ProfileOpt,
    config: Path | None = ConfigOpt,
):
    """Check the environment: dependencies, backends, credentials."""
    checks: list[tuple[str, bool, str]] = []

    import sys

    checks.append(
        (
            "python >= 3.11",
            sys.version_info >= (3, 11),
            f"{sys.version_info.major}.{sys.version_info.minor}",
        )
    )

    for mod, hint in [("cv2", "opencv-python"), ("numpy", "numpy"), ("fastapi", "fastapi")]:
        try:
            __import__(mod)
            checks.append((f"import {mod}", True, "ok"))
        except ImportError:
            checks.append((f"import {mod}", False, f"pip install {hint}"))

    try:
        cfg = _load(config, profile)
        checks.append(("config", True, f"profile={cfg.profile}"))
    except Exception as e:
        checks.append(("config", False, str(e)))
        cfg = None

    try:
        import faster_whisper  # noqa: F401

        checks.append(("stt: faster-whisper", True, "installed"))
    except ImportError:
        checks.append(
            ("stt: faster-whisper", False, 'pip install "lstk-eye\\[stt]" (or mock profile)')
        )

    try:
        import ultralytics  # noqa: F401

        checks.append(("segmenter: ultralytics", True, "installed"))
    except ImportError:
        checks.append(
            ("segmenter: ultralytics", False, 'pip install "lstk-eye\\[seg]" (or mock profile)')
        )

    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_cli = shutil.which("claude") is not None
    checks.append(
        (
            "planner credentials",
            has_key or has_cli,
            "ANTHROPIC_API_KEY set"
            if has_key
            else ("claude CLI found (use planner.backend=claude-cli)" if has_cli else
                  "set ANTHROPIC_API_KEY, or install Claude Code for claude-cli, or use mock"),
        )
    )

    if cfg is not None:
        try:
            cfg.storage.dir.mkdir(parents=True, exist_ok=True)
            probe = cfg.storage.dir / ".doctor"
            probe.write_text("ok")
            probe.unlink()
            checks.append(("runs dir writable", True, str(cfg.storage.dir)))
        except OSError as e:
            checks.append(("runs dir writable", False, str(e)))

    table = Table(title=f"lstk-eye doctor v{__version__}")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")
    ok_all = True
    for name, ok, detail in checks:
        table.add_row(name, "[green]ok[/]" if ok else "[red]FAIL[/]", detail)
        ok_all = ok_all and ok
    console.print(table)
    if not ok_all:
        console.print("[yellow]some checks failed - mock profile works regardless:[/] "
                      "uv run lstk-eye serve --profile mock")
        raise typer.Exit(1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()


@arm_app.command("imu")
def arm_imu(
    seconds: float = typer.Option(8.0, help="How long to listen"),
    config: Path | None = typer.Option(None, "--config", "-c"),
):
    """Listen to the glasses' gyro datagrams and print per-axis rotation
    totals - turn your head LEFT-RIGHT, then nod UP-DOWN, and the axes with
    the largest swings are yaw and pitch (sign included)."""
    import time as _time

    from lstk_eye.arm.imu import HeadGyro

    cfg = load_config(config)
    g = HeadGyro(cfg.arm.imu_port, "x", "y", bias_warmup_s=1.0)
    g.start()
    typer.echo(f"listening udp/{cfg.arm.imu_port} for {seconds:.0f}s ... hold still 1 s, then move")
    tot = [0.0, 0.0, 0.0]
    peak = [0.0, 0.0, 0.0]
    last_seq = None
    t_end = _time.monotonic() + seconds
    while _time.monotonic() < t_end:
        _time.sleep(0.05)
        gx, gy, gz = g.last_gyro
        b = g.bias
        for i, v in enumerate((gx - b[0], gy - b[1], gz - b[2])):
            tot[i] += v * 0.05
            peak[i] = max(peak[i], abs(v))
        if g.samples and g.samples != last_seq:
            last_seq = g.samples
    g.stop()
    typer.echo(f"samples {g.samples} rate ~{g.rate_hz:.0f} Hz bias {tuple(round(v, 2) for v in g.bias)}")
    for name, i in (("x", 0), ("y", 1), ("z", 2)):
        typer.echo(f"  axis {name}: net {tot[i]:+7.1f} deg  peak {peak[i]:6.1f} deg/s")
