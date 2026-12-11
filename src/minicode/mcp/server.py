"""A small Model Context Protocol (MCP) server over stdio.

Implements the parts of MCP that tool servers need: `initialize`, `tools/list`,
`tools/call` and `ping`, as newline-delimited JSON-RPC 2.0 on stdin/stdout. Because it
speaks standard MCP, the same servers also plug into other MCP clients (for example
Claude Desktop or an IDE) without changes.

Rules: stdout carries protocol messages only, logs go to stderr, and a tool that fails
returns `isError: true` with a message instead of crashing the server.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"

# JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


class ToolFailure(Exception):
    """Raise from a tool for an expected, user-facing failure (bad path, file missing...)."""


ToolHandler = Callable[[Any], str | dict[str, Any] | list[Any]]


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: ToolHandler

    def descriptor(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {"name": self.name, "description": self.description, "inputSchema": schema}


class MCPServer:
    def __init__(self, name: str, version: str = "0.1.0") -> None:
        self.name = name
        self.version = version
        self._tools: dict[str, RegisteredTool] = {}

    def tool(
        self, name: str, description: str, input_model: type[BaseModel]
    ) -> Callable[[ToolHandler], ToolHandler]:
        def register(fn: ToolHandler) -> ToolHandler:
            if name in self._tools:
                raise ValueError(f"tool {name!r} registered twice")
            self._tools[name] = RegisteredTool(name, description, input_model, fn)
            return fn

        return register

    # ----- request handling (transport-independent, so it is easy to test) -----
    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Handle one JSON-RPC message. Returns the response, or None for notifications."""
        msg_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str):
            return _error(msg_id, INVALID_REQUEST, "missing method")
        if msg_id is None:  # notification, e.g. notifications/initialized
            return None
        params = message.get("params") or {}
        if method == "initialize":
            return _result(
                msg_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.name, "version": self.version},
                },
            )
        if method == "ping":
            return _result(msg_id, {})
        if method == "tools/list":
            return _result(msg_id, {"tools": [t.descriptor() for t in self._tools.values()]})
        if method == "tools/call":
            return self._call(msg_id, params)
        return _error(msg_id, METHOD_NOT_FOUND, f"unknown method {method}")

    def _call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(str(params.get("name")))
        if tool is None:
            return _error(msg_id, INVALID_PARAMS, f"unknown tool {params.get('name')!r}")
        try:
            args = tool.input_model.model_validate(params.get("arguments") or {})
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return _result(msg_id, _content(f"invalid arguments: {errors}", is_error=True))
        try:
            output = tool.handler(args)
        except ToolFailure as exc:
            return _result(msg_id, _content(str(exc), is_error=True))
        except Exception:  # a buggy tool must not take the server down
            logger.exception("tool %s crashed", tool.name)
            return _result(msg_id, _content("internal tool error", is_error=True))
        text = output if isinstance(output, str) else json.dumps(output, indent=1)
        return _result(msg_id, _content(text, is_error=False))

    # ----- stdio transport -----
    def serve_stdio(self, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                response: dict[str, Any] | None = _error(None, PARSE_ERROR, "invalid JSON")
            else:
                response = (
                    self.handle(message)
                    if isinstance(message, dict)
                    else _error(None, INVALID_REQUEST, "expected an object")
                )
            if response is not None:
                out.write(json.dumps(response) + "\n")
                out.flush()


def _content(text: str, *, is_error: bool) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}
