"""OpenAI-compatible client, tested against a mock transport (no network)."""

from __future__ import annotations

import json

import pytest

httpx = pytest.importorskip("httpx")

from minicode.llm import Message, ModelError, ToolSpec  # noqa: E402
from minicode.llm.openai import OpenAIChatModel  # noqa: E402


def model_with(handler) -> OpenAIChatModel:  # type: ignore[no-untyped-def]
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://llm.test/v1")
    return OpenAIChatModel(model="m", api_key="k", client=client, sleep=lambda _: None)


def test_openai_tool_calls_round_trip() -> None:
    seen: dict = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "workspace__read_file",
                                        "arguments": '{"path": "a.py"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    reply = model_with(handler).complete(
        [Message(role="user", content="hi")],
        [ToolSpec(name="workspace__read_file", description="d", parameters={"type": "object"})],
    )
    assert reply.tool_calls[0].arguments == {"path": "a.py"}
    assert reply.usage.input_tokens == 12
    assert seen["tools"][0]["function"]["name"] == "workspace__read_file"


def test_openai_retries_then_fails() -> None:
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(ModelError, match="after 4 attempts"):
        model_with(handler).complete([Message(role="user", content="x")], [])
    assert calls["n"] == 4


def test_openai_bad_arguments_are_flagged() -> None:
    def handler(req):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "c", "function": {"name": "t", "arguments": "{oops"}}
                            ]
                        }
                    }
                ]
            },
        )

    reply = model_with(handler).complete([Message(role="user", content="x")], [])
    assert "__invalid_json__" in reply.tool_calls[0].arguments


def test_openai_client_error_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    with pytest.raises(ModelError, match="401"):
        model_with(handler).complete([Message(role="user", content="x")], [])
    assert calls["n"] == 1
