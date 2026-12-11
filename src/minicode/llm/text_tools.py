"""Recover tool calls that a model wrote as text instead of using native tool calling.

Many local models (for example some Qwen and Llama builds on Ollama) reply with
`{"name": "read_file", "arguments": {...}}` in the message text, often inside a ```json
block, instead of a real tool call. This module finds those objects and turns them into
ToolCalls, but only for tools the agent actually has, so ordinary JSON answers (a plan,
a review verdict) are never mistaken for tool calls.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

from minicode.llm.base import ToolCall

_ids = itertools.count(1)


def resolve_tool_name(name: str, available: list[str]) -> str | None:
    """Exact match, or a unique match on the part after the server prefix."""
    if name in available:
        return name
    matches = [a for a in available if a.split("__", 1)[-1] == name]
    return matches[0] if len(matches) == 1 else None


def extract_text_tool_calls(text: str, available: list[str]) -> list[ToolCall]:
    if not text or not available or "{" not in text:
        return []
    calls: list[ToolCall] = []
    for obj in _json_values(text):
        for item in obj if isinstance(obj, list) else [obj]:
            call = _to_call(item, available)
            if call is not None:
                calls.append(call)
    return calls


def _to_call(item: Any, available: list[str]) -> ToolCall | None:
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict):  # {"type": "function", "function": {...}}
        item = item["function"]
    raw_name = item.get("name") or item.get("tool")
    if not isinstance(raw_name, str):
        return None
    name = resolve_tool_name(raw_name, available)
    if name is None:
        return None
    args = item.get("arguments", item.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return ToolCall(id=f"text_{next(_ids)}", name=name, arguments=args)


def _json_values(text: str) -> list[Any]:
    """Every top-level JSON object or array that can be decoded from the text."""
    decoder = json.JSONDecoder()
    values: list[Any] = []
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                value, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            values.append(value)
            i = end
        else:
            i += 1
    return values
