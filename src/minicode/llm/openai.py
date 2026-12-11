"""OpenAI-compatible chat completions client with tool calling, retries and backoff."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

from minicode.llm.base import Message, ModelError, ModelReply, ToolCall, ToolSpec, Usage

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class OpenAIChatModel:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_retries = max_retries
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers
        )

    @property
    def name(self) -> str:
        return self._model

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        body: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [_to_wire(m) for m in messages],
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        data = self._post(body)
        try:
            msg = data["choices"][0]["message"]
            calls = [
                ToolCall(
                    id=c["id"],
                    name=c["function"]["name"],
                    arguments=_parse_args(c["function"].get("arguments")),
                )
                for c in msg.get("tool_calls") or []
            ]
            usage = data.get("usage") or {}
            return ModelReply(
                content=msg.get("content") or "",
                tool_calls=calls,
                usage=Usage(
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                ),
            )
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"malformed chat response: {exc}") from exc

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.post("/chat/completions", json=body)
            except httpx.TransportError as exc:
                last = exc
            else:
                if resp.status_code < 400:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        raise ModelError("provider returned invalid JSON") from exc
                    if not isinstance(data, dict):
                        raise ModelError("provider returned a non-object JSON body")
                    return data
                if resp.status_code not in RETRY_STATUS:
                    raise ModelError(f"provider returned {resp.status_code}: {resp.text[:200]}")
                last = ModelError(f"provider returned {resp.status_code}")
            if attempt < self._max_retries:
                delay = min(20.0, 1.0 * 2**attempt) + random.uniform(0, 0.5)
                logger.warning("model call failed, retrying in %.1fs", delay)
                self._sleep(delay)
        raise ModelError(f"model call failed after {self._max_retries + 1} attempts: {last}")

    def close(self) -> None:
        self._client.close()


def _to_wire(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for c in m.tool_calls
        ]
    if m.role == "tool":
        out["tool_call_id"] = m.tool_call_id
    return out


def _parse_args(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError:
        return {"__invalid_json__": str(raw)[:500]}
    return value if isinstance(value, dict) else {"__invalid_json__": str(raw)[:500]}
