"""Planner backed by the Anthropic API (structured outputs + vision)."""

from pydantic import BaseModel

from lstk_eye.config import PlannerConfig
from lstk_eye.errors import PlanningError
from lstk_eye.pipeline.planner.vision_base import (
    VisionPlanner,
    _LocateOut,
    _PlanOut,
    _StepOut,
    b64,
)

__all__ = ["AnthropicPlanner", "_LocateOut", "_PlanOut", "_StepOut"]


class AnthropicPlanner(VisionPlanner):
    default_model = "claude-opus-5"

    def __init__(self, cfg: PlannerConfig, client=None):
        super().__init__(cfg)
        self._client = client  # injectable for tests; real client built lazily

    def _get_client(self):
        if self._client is None:
            import anthropic

            kwargs = {"timeout": self._cfg.timeout_s}
            if self._cfg.base_url:
                kwargs["base_url"] = self._cfg.base_url
            if self._cfg.api_key:
                kwargs["api_key"] = self._cfg.api_key
            # Zero-arg otherwise: resolves ANTHROPIC_API_KEY / auth profile.
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _ask(self, system, history, image, media_type, text, schema: type[BaseModel]):
        import anthropic

        messages: list[dict] = []
        # Earlier turns as plain text: their photos are gone, but the wearer's
        # follow-ups build on what was already said.
        for past_q, past_a in history:
            messages.append({"role": "user", "content": past_q})
            messages.append({"role": "assistant", "content": past_a})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64(image)},
                    },
                    {"type": "text", "text": text},
                ],
            }
        )
        max_tokens = self._cfg.max_tokens
        if schema is _LocateOut:
            max_tokens = min(max_tokens, 2000)
        try:
            response = self._get_client().messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                output_config={"effort": self._cfg.effort},
                system=system,
                messages=messages,
                output_format=schema,
            )
        except anthropic.AuthenticationError as e:
            raise PlanningError(
                "Anthropic API authentication failed - set ANTHROPIC_API_KEY "
                "or run with --profile mock"
            ) from e
        except anthropic.APIError as e:
            raise PlanningError(f"Anthropic API error: {e}") from e

        if response.stop_reason == "refusal":
            raise PlanningError("model declined the request (stop_reason=refusal)")
        parsed = response.parsed_output
        if parsed is None:
            raise PlanningError("model output did not match the schema")
        return parsed
