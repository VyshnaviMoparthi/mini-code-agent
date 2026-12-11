"""Deterministic model for tests, demos and eval-harness checks: replies come from a function."""

from __future__ import annotations

from collections.abc import Callable

from minicode.llm.base import Message, ModelReply, ToolSpec

Responder = Callable[[list[Message], list[ToolSpec]], ModelReply]


class ScriptedModel:
    def __init__(self, responder: Responder, name: str = "scripted") -> None:
        self._responder = responder
        self._name = name
        self.calls: list[tuple[list[Message], list[ToolSpec]]] = []

    @property
    def name(self) -> str:
        return self._name

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        self.calls.append((list(messages), list(tools)))
        return self._responder(messages, tools)
