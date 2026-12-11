"""MCP client: starts a server as a subprocess and talks JSON-RPC over its stdin/stdout."""

from __future__ import annotations

import itertools
import json
import queue
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

from minicode.mcp.server import PROTOCOL_VERSION


class MCPError(RuntimeError):
    pass


@dataclass(frozen=True)
class RemoteTool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolOutput:
    text: str
    is_error: bool


class MCPClient:
    def __init__(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 150.0,
    ) -> None:
        self.command = command
        self.timeout_s = timeout_s
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.server_info: dict[str, Any] = {}

    # ----- lifecycle -----
    def initialize(self) -> MCPClient:
        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "minicode", "version": "0.1.0"},
            },
        )
        self.server_info = result.get("serverInfo", {})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    def close(self) -> None:
        if self._proc.poll() is None:
            assert self._proc.stdin is not None
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def __enter__(self) -> MCPClient:
        return self.initialize()

    def __exit__(self, *_: object) -> None:
        self.close()

    # ----- MCP methods -----
    def list_tools(self) -> list[RemoteTool]:
        result = self._request("tools/list", {})
        return [
            RemoteTool(t["name"], t.get("description", ""), t.get("inputSchema", {}))
            for t in result.get("tools", [])
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(
            block.get("text", "")
            for block in result.get("content", [])
            if block.get("type") == "text"
        )
        return ToolOutput(text=text, is_error=bool(result.get("isError")))

    # ----- transport -----
    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:  # one request in flight at a time keeps ids and replies in order
            msg_id = next(self._ids)
            self._send({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params})
            while True:
                try:
                    line = self._lines.get(timeout=self.timeout_s)
                except queue.Empty as exc:
                    raise MCPError(f"{method} timed out after {self.timeout_s}s") from exc
                if line is None:
                    raise MCPError(f"server {self.command[0]} exited")
                message = json.loads(line)
                if message.get("id") != msg_id:
                    continue  # ignore server notifications and stale replies
                if "error" in message:
                    raise MCPError(message["error"].get("message", "unknown error"))
                result = message.get("result", {})
                return result if isinstance(result, dict) else {}

    def _send(self, message: dict[str, Any]) -> None:
        if self._proc.poll() is not None or self._proc.stdin is None:
            raise MCPError("server is not running")
        self._proc.stdin.write(json.dumps(message) + "\n")
        self._proc.stdin.flush()

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            if line.strip():
                self._lines.put(line)
        self._lines.put(None)
