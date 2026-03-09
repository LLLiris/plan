"""Thin wrapper around Volcengine / OpenAI-compatible chat API."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterator
from typing import Any
from urllib import request as urllib_request


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    ok: bool
    content: str
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None


class LLMClient:
    """Calls Volcengine DeepSeek V3 (OpenAI-compatible /chat/completions)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        llm_cfg = cfg.get("llm", {})
        self.model = str(llm_cfg.get("model", "deepseek-v3-2-251201"))
        self.base_url = str(llm_cfg.get("base_url", "")).strip().rstrip("/")
        self.max_tokens = int(llm_cfg.get("max_tokens", 4096))
        self.temperature = float(llm_cfg.get("temperature", 0.3))

        raw_key = str(llm_cfg.get("api_key", ""))
        if raw_key.startswith("${") and raw_key.endswith("}"):
            env_name = raw_key[2:-1].strip()
            raw_key = os.getenv(env_name, "")
        self.api_key = raw_key

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(url=url, data=data, headers=headers, method="POST")

        try:
            with urllib_request.urlopen(req, timeout=120) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                choice = raw.get("choices", [{}])[0]
                content = choice.get("message", {}).get("content", "")
                usage = raw.get("usage", {})
                return LLMResponse(ok=True, content=content, usage=usage)
        except Exception as exc:
            return LLMResponse(ok=False, content="", error=str(exc))

    def chat_stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield OpenAI-compatible streaming chunks.

        Yields dict items in one of these forms:
        - {"type": "delta", "content": "..."}
        - {"type": "error", "error": "..."}
        - {"type": "done"}
        """
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(url=url, data=data, headers=headers, method="POST")

        try:
            with urllib_request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue

                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        yield {"type": "done"}
                        return

                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue

                    choices = obj.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    text = delta.get("content", "")
                    if text:
                        yield {"type": "delta", "content": text}
        except Exception as exc:
            yield {"type": "error", "error": str(exc)}
