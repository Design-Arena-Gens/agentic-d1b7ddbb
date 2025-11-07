from __future__ import annotations

import os
from typing import Any, Dict

from .state import LLMProvider, LLMSettings

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None  # type: ignore[assignment]


class LLMClient:
    def __init__(self, settings: LLMSettings):
        self.settings = settings
        self.provider = settings.provider
        self._client = self._init_client()

    def _init_client(self) -> Any:
        if self.provider == LLMProvider.OPENAI:
            if OpenAI is None:  # pragma: no cover
                raise RuntimeError("openai package not installed")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY not configured")
            return OpenAI(api_key=api_key, timeout=self.settings.timeout_seconds)

        if self.provider == LLMProvider.ANTHROPIC:
            if anthropic is None:  # pragma: no cover
                raise RuntimeError("anthropic package not installed")
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY not configured")
            return anthropic.Anthropic(api_key=api_key, timeout=self.settings.timeout_seconds)

        raise ValueError(f"Unsupported provider: {self.provider}")

    def complete(self, prompt: str, system: str | None = None) -> str:
        if self.provider == LLMProvider.OPENAI:
            response = self._client.chat.completions.create(
                model=self.settings.model,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                messages=[
                    {"role": "system", "content": system or "You are a data analyst."},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or ""

        if self.provider == LLMProvider.ANTHROPIC:
            response = self._client.messages.create(
                model=self.settings.model,
                max_tokens=self.settings.max_tokens,
                temperature=self.settings.temperature,
                system=system or "You are a data analyst.",
                messages=[{"role": "user", "content": prompt}],
            )
            if not response.content:
                return ""
            # anthropic SDK returns structured content blocks
            texts = [block.text for block in response.content if getattr(block, "text", None)]
            return "\n".join(texts)

        raise ValueError(f"Unsupported provider: {self.provider}")

    def structured(
        self, prompt: str, schema_description: str, system: str | None = None
    ) -> Dict[str, Any]:
        instructions = (
            f"{prompt}\n\nRespond strictly as JSON that conforms to: {schema_description}"
        )
        completion = self.complete(instructions, system=system)
        import json

        completion = completion.strip()
        if completion.startswith("```"):
            completion = completion.strip("`")
            if completion.lower().startswith("json"):
                completion = completion[4:]
        return json.loads(completion)
