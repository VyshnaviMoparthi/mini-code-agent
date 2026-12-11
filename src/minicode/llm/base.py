"""Chat model interface (OpenAI-style messages and tool calls)."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None  # set on role="tool"
    name: str | None = None  # tool name on role="tool"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class ModelReply(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ChatModel(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> ModelReply: ...


class ModelError(RuntimeError):
    """The model provider failed after retries or returned something unusable."""
