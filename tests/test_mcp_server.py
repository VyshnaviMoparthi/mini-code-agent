from __future__ import annotations

import io
import json

from pydantic import BaseModel

from conftest import DOCS
from minicode.mcp import MCPClient, MCPServer, ToolFailure, ToolHub


class EchoIn(BaseModel):
    text: str


def make_server() -> MCPServer:
    server = MCPServer("test")

    @server.tool("echo", "Echo text back.", EchoIn)
    def echo(args: EchoIn) -> str:
        return args.text

    @server.tool("fail", "Always fails.", EchoIn)
    def fail(args: EchoIn) -> str:
        raise ToolFailure("nope: " + args.text)

    @server.tool("crash", "Has a bug.", EchoIn)
    def crash(args: EchoIn) -> str:
        raise RuntimeError("secret internals")

    return server


def call(server: MCPServer, method: str, params: dict | None = None, msg_id: int = 1) -> dict:
    response = server.handle({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params})
    assert response is not None
    return response


def test_initialize_and_list_tools() -> None:
    server = make_server()
    init = call(server, "initialize", {"protocolVersion": "2025-06-18"})["result"]
    assert init["serverInfo"]["name"] == "test"
    assert "tools" in init["capabilities"]
    tools = call(server, "tools/list")["result"]["tools"]
    echo = next(t for t in tools if t["name"] == "echo")
    assert echo["inputSchema"]["required"] == ["text"]


def test_tool_call_results_and_errors() -> None:
    server = make_server()
    ok = call(server, "tools/call", {"name": "echo", "arguments": {"text": "hi"}})["result"]
    assert ok == {"content": [{"type": "text", "text": "hi"}], "isError": False}

    bad_args = call(server, "tools/call", {"name": "echo", "arguments": {}})["result"]
    assert bad_args["isError"] and "invalid arguments" in bad_args["content"][0]["text"]

    failed = call(server, "tools/call", {"name": "fail", "arguments": {"text": "x"}})["result"]
    assert failed["isError"] and failed["content"][0]["text"] == "nope: x"

    crashed = call(server, "tools/call", {"name": "crash", "arguments": {"text": "x"}})["result"]
    assert crashed["isError"] and "secret" not in crashed["content"][0]["text"]

    unknown = call(server, "tools/call", {"name": "missing", "arguments": {}})
    assert unknown["error"]["code"] == -32602
    assert call(server, "nope")["error"]["code"] == -32601


def test_notifications_get_no_reply_and_stdio_framing() -> None:
    server = make_server()
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    stdin = io.StringIO(
        '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        "not json\n"
        '{"jsonrpc":"2.0","id":7,"method":"ping"}\n'
    )
    stdout = io.StringIO()
    server.serve_stdio(stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 7, "result": {}}


def test_real_subprocess_round_trip() -> None:
    cmd = ToolHub.python_server("minicode.servers.knowledge", str(DOCS))
    with MCPClient(cmd) as client:
        assert client.server_info["name"] == "knowledge"
        names = {t.name for t in client.list_tools()}
        assert names == {"search_docs", "read_doc"}
        out = client.call_tool("search_docs", {"query": "never use print, use logging"})
        assert not out.is_error and "logging.md" in out.text
