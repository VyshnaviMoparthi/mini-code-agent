"""ToolHub: connects to several MCP servers and gives each agent only the tools it may use.

Tools are exposed to the model as `<server>__<tool>` (for example `workspace__read_file`),
so two servers can have tools with the same name. Each agent gets an allowlist of these
names; a call to anything else is refused before it reaches a server.
"""

from __future__ import annotations

import fnmatch
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from minicode.llm.base import ToolSpec
from minicode.mcp.client import MCPClient, RemoteTool, ToolOutput

SEP = "__"
MAX_OUTPUT_CHARS = 12_000


class ToolClient(Protocol):
    def list_tools(self) -> list[RemoteTool]: ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class HubTool:
    server: str
    remote: RemoteTool

    @property
    def qualified_name(self) -> str:
        return f"{self.server}{SEP}{self.remote.name}"

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.qualified_name,
            description=self.remote.description,
            parameters=self.remote.input_schema or {"type": "object", "properties": {}},
        )


class ToolHub:
    def __init__(self, clients: dict[str, ToolClient]) -> None:
        self._clients = clients
        self._tools: dict[str, HubTool] = {}
        for server, client in clients.items():
            for remote in client.list_tools():
                tool = HubTool(server, remote)
                self._tools[tool.qualified_name] = tool

    @classmethod
    def launch(cls, servers: dict[str, list[str]], *, cwd: str | None = None) -> ToolHub:
        clients: dict[str, ToolClient] = {}
        try:
            for name, command in servers.items():
                clients[name] = MCPClient(command, cwd=cwd).initialize()
        except Exception:
            for client in clients.values():
                client.close()
            raise
        return cls(clients)

    @staticmethod
    def python_server(module: str, *args: str) -> list[str]:
        """Command to run one of our servers with the current interpreter."""
        return [sys.executable, "-m", module, *args]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self, allow: Iterable[str]) -> list[ToolSpec]:
        patterns = list(allow)
        return [t.spec() for n, t in sorted(self._tools.items()) if _allowed(n, patterns)]

    def call(self, name: str, arguments: dict[str, Any], allow: Iterable[str]) -> ToolOutput:
        if not _allowed(name, list(allow)):
            return ToolOutput(f"tool {name!r} is not available to this agent", is_error=True)
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutput(f"unknown tool {name!r}", is_error=True)
        if "__invalid_json__" in arguments:
            return ToolOutput("arguments were not valid JSON; send a JSON object", is_error=True)
        out = self._clients[tool.server].call_tool(tool.remote.name, arguments)
        if len(out.text) > MAX_OUTPUT_CHARS:
            cut = len(out.text) - MAX_OUTPUT_CHARS
            out = ToolOutput(
                out.text[:MAX_OUTPUT_CHARS] + f"\n...[{cut} chars truncated]", out.is_error
            )
        return out

    def close(self) -> None:
        for client in self._clients.values():
            client.close()

    def __enter__(self) -> ToolHub:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _allowed(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)
