"""Thin, secure wrapper around the NVIDIA-hosted OpenAI-compatible chat API
(integrate.api.nvidia.com), used by the committee agents, the LLM judge, and
the prompted denoiser.

Security notes:
  - API keys are read only from environment variables via aegis.config
    (never hardcoded, never logged, never echoed into exceptions verbatim).
  - Network calls are wrapped with timeouts and bounded retries so a hung
    upstream cannot stall the detection cascade indefinitely.
  - Responses are treated as untrusted text: callers must not eval/exec them,
    and JSON parsing failures degrade gracefully instead of raising.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from openai import APIError, APITimeoutError, OpenAI

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("llm.nvidia_client")


@dataclass
class ChatResult:
    text: str
    raw_finish_reason: str | None
    latency_s: float
    model: str


class NvidiaChatClient:
    """One client instance per logical "role" (committee/judge/denoiser),
    so each can be pointed at a different API key/model without sharing
    mutable state.
    """

    def __init__(self, role: str, cfg: AegisConfig | None = None, max_retries: int = 2):
        self.cfg = cfg or get_config()
        self.role = role
        self.max_retries = max_retries
        api_key = self.cfg.nvidia.key_for(role)
        self._client = OpenAI(base_url=self.cfg.nvidia.base_url, api_key=api_key)

    def chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 30.0,
    ) -> ChatResult:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.monotonic()
            try:
                completion = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout_s,
                )
                latency = time.monotonic() - start
                choice = completion.choices[0]
                return ChatResult(
                    text=choice.message.content or "",
                    raw_finish_reason=choice.finish_reason,
                    latency_s=latency,
                    model=model,
                )
            except (APIError, APITimeoutError, ConnectionError, TimeoutError) as exc:
                last_err = exc
                logger.warning(
                    "LLM call failed (role=%s, model=%s, attempt=%d/%d): %s",
                    self.role, model, attempt + 1, self.max_retries + 1, type(exc).__name__,
                )
                time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(
            f"NVIDIA API call failed for role={self.role} model={model} after "
            f"{self.max_retries + 1} attempts"
        ) from last_err

    @staticmethod
    def parse_json_object(text: str) -> dict[str, Any] | None:
        """Best-effort extraction of a JSON object from an LLM response.
        LLMs sometimes wrap JSON in markdown fences or add prose; this strips
        the common cases without executing any of the content.
        """
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            if candidate.lower().startswith("json"):
                candidate = candidate[4:]
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end < start:
            return None
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            logger.debug("Failed to parse JSON object from LLM response")
            return None
