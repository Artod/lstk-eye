"""Planner for any OpenAI-compatible chat API: OpenAI itself, or on-prem
servers that speak the same protocol (vLLM, Ollama, LM Studio, llama.cpp
server). Point ``planner.base_url`` at the server and pick a vision-capable
model; the key comes from ``planner.api_key`` or OPENAI_API_KEY (local
servers usually accept anything).

Structured output is requested via ``response_format`` (json_schema); if a
server ignores it, the JSON in the reply is still parsed and validated.
"""

import json
import re

from pydantic import BaseModel

from lstk_eye.config import PlannerConfig
from lstk_eye.errors import PlanningError
from lstk_eye.pipeline.planner.vision_base import VisionPlanner, b64

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


class OpenAIPlanner(VisionPlanner):
    default_model = "gpt-4o-mini"

    def __init__(self, cfg: PlannerConfig, client=None):
        super().__init__(cfg)
        self._client = client

    def _get_client(self):
        if self._client is None:
            import openai

            kwargs = {"timeout": self._cfg.timeout_s}
            if self._cfg.base_url:
                kwargs["base_url"] = self._cfg.base_url
            if self._cfg.api_key:
                kwargs["api_key"] = self._cfg.api_key
            elif self._cfg.base_url:
                kwargs["api_key"] = "local"  # on-prem servers rarely check
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def _ask(self, system, history, image, media_type, text, schema: type[BaseModel]):
        messages: list[dict] = [{"role": "system", "content": system}]
        for past_q, past_a in history:
            messages.append({"role": "user", "content": past_q})
            messages.append({"role": "assistant", "content": past_a})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{b64(image)}"},
                    },
                    {"type": "text", "text": text},
                ],
            }
        )
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__.strip("_"), "schema": schema.model_json_schema()},
        }
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=messages,
                response_format=response_format,
                temperature=0.0,
                max_tokens=min(self._cfg.max_tokens, 4000),
            )
        except Exception as e:
            raise PlanningError(f"OpenAI-compatible API error: {e}") from e
        try:
            content = response.choices[0].message.content or ""
        except (AttributeError, IndexError) as e:
            raise PlanningError("OpenAI-compatible API returned no choices") from e
        return _parse(content, schema)


def _parse(content: str, schema: type[BaseModel]) -> BaseModel:
    text = content.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return schema.model_validate_json(text)
    except ValueError:
        pass
    # Some servers wrap or prefix the JSON; take the outermost object.
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return schema.model_validate(json.loads(text[start : end + 1]))
        except (ValueError, TypeError) as e:
            raise PlanningError(f"model output did not match the schema: {e}") from e
    raise PlanningError("model output did not contain JSON")
