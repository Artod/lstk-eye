"""Planner backed by Google Gemini (google-genai SDK, JSON schema output).

Key: GEMINI_API_KEY (or planner.api_key). Model: planner.model, default a
Flash model - perception calls want low latency over depth.
"""

from pydantic import BaseModel

from lstk_eye.config import PlannerConfig
from lstk_eye.errors import PlanningError
from lstk_eye.pipeline.planner.vision_base import VisionPlanner


class GeminiPlanner(VisionPlanner):
    default_model = "gemini-3.5-flash-lite"

    def __init__(self, cfg: PlannerConfig, client=None):
        super().__init__(cfg)
        self._client = client
        # Thinking costs seconds on perception calls; which "off" spelling a
        # model accepts differs (thinking_budget=0 / thinking_level=minimal /
        # neither), so the first accepted variant is remembered per process.
        self._thinking_idx = 0

    def _get_client(self):
        if self._client is None:
            from google import genai

            kwargs = {}
            if self._cfg.api_key:
                kwargs["api_key"] = self._cfg.api_key
            # Zero-arg otherwise: the SDK reads GEMINI_API_KEY / GOOGLE_API_KEY.
            self._client = genai.Client(**kwargs)
        return self._client

    def _ask(self, system, history, image, media_type, text, schema: type[BaseModel]):
        from google.genai import types

        contents: list = []
        for past_q, past_a in history:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=past_q)]))
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=past_a)]))
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image, mime_type=media_type),
                    types.Part.from_text(text=text),
                ],
            )
        )
        variants = [
            types.ThinkingConfig(thinking_budget=0),
            types.ThinkingConfig(thinking_level="minimal"),
            None,
        ]
        response = None
        while response is None:
            thinking = variants[self._thinking_idx]
            config = types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.0,
                max_output_tokens=min(self._cfg.max_tokens, 4000),
                http_options=types.HttpOptions(timeout=int(self._cfg.timeout_s * 1000)),
                **({"thinking_config": thinking} if thinking is not None else {}),
            )
            try:
                response = self._get_client().models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as e:  # the SDK raises a family of ClientError/ServerError
                msg = str(e)
                if (
                    "INVALID_ARGUMENT" in msg
                    and thinking is not None
                    and self._thinking_idx < len(variants) - 1
                ):
                    self._thinking_idx += 1  # this model spells "no thinking" differently
                    continue
                raise PlanningError(f"Gemini API error: {e}") from e
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        raw = getattr(response, "text", None)
        if not raw:
            raise PlanningError("Gemini returned no content (blocked or empty)")
        try:
            return schema.model_validate_json(raw)
        except ValueError as e:
            raise PlanningError(f"Gemini output did not match the schema: {e}") from e
