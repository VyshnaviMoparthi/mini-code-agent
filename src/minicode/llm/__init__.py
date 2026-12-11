"""Chat models."""

from minicode.config import Settings
from minicode.llm.base import (
    ChatModel,
    Message,
    ModelError,
    ModelReply,
    ToolCall,
    ToolSpec,
    Usage,
)
from minicode.llm.scripted import ScriptedModel


def build_model(settings: Settings, *, planner: bool = False) -> ChatModel:
    from minicode.llm.openai import OpenAIChatModel

    return OpenAIChatModel(
        model=(settings.planner_model or settings.model) if planner else settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=settings.temperature,
        timeout_s=settings.http_timeout_s,
        max_retries=settings.http_max_retries,
    )


__all__ = [
    "ChatModel",
    "Message",
    "ModelError",
    "ModelReply",
    "ScriptedModel",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "build_model",
]
