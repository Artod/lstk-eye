"""Provider-agnostic vision planner.

Everything a vision LLM planner does that is NOT talking to a specific API
lives here: the Set-of-Marks plan flow, the direct-pointing locate flow with
its self-directed zoom loop and coordinate mapping, output validation, and
the response schemas. A backend (Anthropic, Gemini, an OpenAI-compatible
server such as vLLM/Ollama/LM Studio) implements a single method - ``_ask``
- that sends one image + text and returns the parsed structured object.

Adding a provider = one small module with ``_ask`` and a factory branch;
the wire protocol, prompts and zoom logic are shared and tested once.
"""

from __future__ import annotations

import base64
import logging
from abc import abstractmethod
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from lstk_eye.config import PlannerConfig
from lstk_eye.errors import PlanningError
from lstk_eye.pipeline.interfaces import Planner
from lstk_eye.pipeline.planner.prompts import LOCATE_PROMPT, SYSTEM_PROMPT, build_user_text
from lstk_eye.pipeline.types import LocateResult, Plan, PlanStep, SegMask

log = logging.getLogger(__name__)

# The wide first locate view is downscaled to this width: cheaper prefill,
# and the model asks for a zoom crop (native pixels) when it needs detail.
_LOCATE_WIDE_PX = 800
_LOCATE_ROUNDS = 3
_HISTORY_TURNS = 6


class _StepOut(BaseModel):
    label: str = Field(description="Instruction shown on the HUD, ASCII, max ~42 chars")
    mark_id: int | None = Field(
        description="Mark number the arrow points at, or null for text-only steps"
    )
    detail: str | None = Field(default=None, description="Optional longer wording, not displayed")


class _PlanOut(BaseModel):
    steps: list[_StepOut]
    summary: str | None = Field(default=None, description="One-line summary of the whole answer")


class _LocateOut(BaseModel):
    status: Literal["found", "not_visible", "zoom"]
    label: str = Field(description="ONE short word naming the target object")
    x: float | None = Field(default=None, description="normalized center x in THIS image")
    y: float | None = Field(default=None, description="normalized center y in THIS image")
    box_w: float | None = Field(default=None, description="tight box width, normalized")
    box_h: float | None = Field(default=None, description="tight box height, normalized")
    zoom_x: float | None = Field(default=None, description="zoom region left, normalized")
    zoom_y: float | None = Field(default=None, description="zoom region top, normalized")
    zoom_w: float | None = Field(default=None, description="zoom region width, normalized")
    zoom_h: float | None = Field(default=None, description="zoom region height, normalized")


class VisionPlanner(Planner):
    """Base for planners backed by a vision LLM with structured output."""

    #: Model used when the config leaves ``model`` empty.
    default_model: str = ""

    def __init__(self, cfg: PlannerConfig):
        self._cfg = cfg

    @property
    def model(self) -> str:
        return self._cfg.model or self.default_model

    # --- backend contract ---------------------------------------------------

    @abstractmethod
    def _ask(
        self,
        system: str,
        history: list[tuple[str, str]],
        image: bytes,
        media_type: str,
        text: str,
        schema: type[BaseModel],
    ) -> BaseModel:
        """One round trip: image + text (+ prior turns as plain text) in,
        an instance of ``schema`` out. Raise PlanningError on API failure,
        refusal, or output that does not fit the schema."""

    # --- shared flows -------------------------------------------------------

    def plan(
        self,
        marked_png: bytes,
        question: str,
        marks: list[SegMask],
        history: list[tuple[str, str]] | None = None,
    ) -> Plan:
        mark_ids = [m.mark_id for m in marks]
        out = self._ask(
            SYSTEM_PROMPT,
            list(history or [])[-_HISTORY_TURNS:],
            marked_png,
            "image/png",
            build_user_text(question, mark_ids, self._cfg.max_steps),
            _PlanOut,
        )
        if not isinstance(out, _PlanOut):
            raise PlanningError("model output did not match the plan schema")
        return self._validate(out, set(mark_ids))

    def locate(self, image_bgr, question, history=None):
        """Direct pointing with a self-directed zoom loop: the model
        localizes the target itself and requests crops when the detail is
        too small, so any object scale (a pin on a board) resolves precisely."""
        region = (0.0, 0.0, 1.0, 1.0)  # absolute region the current image shows
        current = image_bgr
        note = ""
        label = "target"
        for round_i in range(_LOCATE_ROUNDS):
            send = current
            if round_i == 0 and current.shape[1] > _LOCATE_WIDE_PX:
                scale = _LOCATE_WIDE_PX / current.shape[1]
                send = cv2.resize(current, None, fx=scale, fy=scale)
            ok, jpg = cv2.imencode(".jpg", send, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise PlanningError("could not encode frame for the model")
            out = self._ask(
                LOCATE_PROMPT,
                list(history or [])[-_HISTORY_TURNS:],
                jpg.tobytes(),
                "image/jpeg",
                f"{note}{question}",
                _LocateOut,
            )
            if not isinstance(out, _LocateOut):
                raise PlanningError("model output did not match the locate schema")
            out = _normalize_units(out)
            label = (out.label or label).strip() or "target"
            log.info(
                "locate round %d: status=%s label=%s xy=(%s, %s) box=(%s, %s) "
                "zoom=(%s, %s, %s, %s) region=%s",
                round_i, out.status, label, out.x, out.y, out.box_w, out.box_h,
                out.zoom_x, out.zoom_y, out.zoom_w, out.zoom_h,
                tuple(round(v, 3) for v in region),
            )

            rx, ry, rw, rh = region
            if out.status == "not_visible":
                return LocateResult(found=False, label=label)
            if out.status == "found" and out.x is not None and out.y is not None:
                px = rx + min(max(out.x, 0.0), 1.0) * rw
                py = ry + min(max(out.y, 0.0), 1.0) * rh
                bw = min(max(out.box_w or 0.12, 0.01), 1.0) * rw
                bh = min(max(out.box_h or 0.12, 0.01), 1.0) * rh
                bx = min(max(px - bw / 2, 0.0), 1.0 - bw)
                by = min(max(py - bh / 2, 0.0), 1.0 - bh)
                return LocateResult(
                    found=True, label=label, point=(px, py), bbox=(bx, by, bw, bh)
                )
            if out.status == "zoom" and out.zoom_w and out.zoom_h:
                zx = rx + min(max(out.zoom_x or 0.0, 0.0), 1.0) * rw
                zy = ry + min(max(out.zoom_y or 0.0, 0.0), 1.0) * rh
                zw = max(min(out.zoom_w, 1.0) * rw, 0.05)
                zh = max(min(out.zoom_h, 1.0) * rh, 0.05)
                zx = min(max(zx, 0.0), 1.0 - zw)
                zy = min(max(zy, 0.0), 1.0 - zh)
                fh, fw = image_bgr.shape[:2]
                crop = image_bgr[
                    int(zy * fh) : int((zy + zh) * fh), int(zx * fw) : int((zx + zw) * fw)
                ]
                if crop.size == 0:
                    break
                current = crop
                region = (zx, zy, zw, zh)
                note = "(Zoomed view of the region you requested.) "
                continue
            break
        return LocateResult(found=False, label=label)

    def _validate(self, out: _PlanOut, valid_ids: set[int]) -> Plan:
        steps: list[PlanStep] = []
        for s in out.steps[: self._cfg.max_steps]:
            label = s.label.strip()
            if not label:
                continue
            mark_id = s.mark_id if s.mark_id in valid_ids else None
            steps.append(PlanStep(label=label, mark_id=mark_id, detail=s.detail))
        if not steps:
            raise PlanningError("planner returned no usable steps")
        return Plan(steps=steps, summary=out.summary)


def _normalize_units(out: _LocateOut) -> _LocateOut:
    """Coordinates are asked for in 0..1, but some models answer in their
    native 0..1000 convention (Gemini) - detect and rescale, field by field."""
    fields = ("x", "y", "box_w", "box_h", "zoom_x", "zoom_y", "zoom_w", "zoom_h")
    vals = {f: getattr(out, f) for f in fields}
    if any(v is not None and v > 1.0 for v in vals.values()):
        for f, v in vals.items():
            if v is not None and v > 1.0:
                vals[f] = min(v / 1000.0, 1.0)
        return out.model_copy(update=vals)
    return out


def b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


__all__ = ["VisionPlanner", "_LocateOut", "_PlanOut", "_StepOut", "b64", "np"]
