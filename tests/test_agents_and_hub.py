from __future__ import annotations

from typing import Any

import pytest

from minicode.agents import Agent, Budget, BudgetExceeded, parse_plan, parse_review
from minicode.llm import Message, ModelReply, ScriptedModel, ToolCall, ToolSpec, Usage
from minicode.mcp import RemoteTool, ToolHub, ToolOutput
from minicode.tracing import Tracer


class FakeClient:
    def __init__(self, tools: list[str], output: str = "ok") -> None:
        self.tools = tools
        self.output = output
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def list_tools(self) -> list[RemoteTool]:
        return [RemoteTool(t, f"{t} tool", {"type": "object"}) for t in self.tools]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        self.calls.append((name, arguments))
        return ToolOutput(self.output, is_error=False)

    def close(self) -> None:
        pass


def make_hub(output: str = "ok") -> tuple[ToolHub, FakeClient, FakeClient]:
    ws = FakeClient(["read_file", "write_file", "run_tests"], output)
    kb = FakeClient(["search_docs"])
    return ToolHub({"workspace": ws, "knowledge": kb}), ws, kb


def test_hub_namespaces_and_filters_tools() -> None:
    hub, ws, _ = make_hub()
    assert hub.names() == [
        "knowledge__search_docs",
        "workspace__read_file",
        "workspace__run_tests",
        "workspace__write_file",
    ]
    assert [s.name for s in hub.specs(["workspace__read*", "knowledge__*"])] == [
        "knowledge__search_docs",
        "workspace__read_file",
    ]
    refused = hub.call("workspace__write_file", {"path": "x"}, allow=["workspace__read_file"])
    assert refused.is_error and "not available" in refused.text and ws.calls == []
    assert hub.call("workspace__nope", {}, allow=["*"]).is_error
    assert hub.call("workspace__read_file", {"__invalid_json__": "{"}, allow=["*"]).is_error


def test_hub_truncates_huge_output() -> None:
    hub, _, _ = make_hub(output="x" * 50_000)
    out = hub.call("workspace__read_file", {}, allow=["*"])
    assert len(out.text) < 13_000 and "truncated" in out.text


def scripted(*replies: ModelReply) -> ScriptedModel:
    queue = list(replies)
    return ScriptedModel(lambda m, t: queue.pop(0))


def test_agent_loop_runs_tools_and_tracks_edits(tmp_path) -> None:
    hub, ws, _ = make_hub()
    model = scripted(
        ModelReply(
            tool_calls=[ToolCall(id="1", name="workspace__read_file", arguments={"path": "a.py"})],
            usage=Usage(input_tokens=10, output_tokens=2),
        ),
        ModelReply(
            tool_calls=[
                ToolCall(
                    id="2", name="workspace__write_file", arguments={"path": "a.py", "content": "x"}
                )
            ]
        ),
        ModelReply(content="done"),
    )
    agent = Agent("coder", "You are the CODER", model, ("workspace__*",))
    tracer = Tracer(tmp_path)
    run = agent.run("fix it", hub, tracer, Budget(10))
    assert run.text == "done" and run.steps == 3 and run.finished
    assert run.tool_calls == ["workspace__read_file", "workspace__write_file"]
    assert run.edited_files == ["a.py"]
    assert ws.calls[0] == ("read_file", {"path": "a.py"})
    assert tracer.usage.input_tokens == 10 and tracer.tool_calls == 2
    # the model saw only its allowed tools, and tool results came back as role=tool
    _, tools = model.calls[0]
    assert {t.name for t in tools} == {
        "workspace__read_file",
        "workspace__write_file",
        "workspace__run_tests",
    }
    last_messages, _ = model.calls[-1]
    assert last_messages[-1].role == "tool" and last_messages[-1].tool_call_id == "2"
    assert tracer.path is not None and tracer.path.read_text().count("\n") == 5


def test_agent_step_limit_and_budget(tmp_path) -> None:
    hub, _, _ = make_hub()
    looping = ScriptedModel(
        lambda m, t: ModelReply(
            tool_calls=[ToolCall(id="x", name="workspace__read_file", arguments={})]
        )
    )
    agent = Agent("coder", "You are the CODER", looping, ("workspace__*",), max_steps=3)
    run = agent.run("loop", hub, Tracer(), Budget(100))
    assert not run.finished and run.steps == 3
    with pytest.raises(BudgetExceeded):
        agent.run("loop", hub, Tracer(), Budget(2))


def test_agent_without_hub_reports_tool_error() -> None:
    model = scripted(
        ModelReply(tool_calls=[ToolCall(id="1", name="workspace__read_file", arguments={})]),
        ModelReply(content="ok"),
    )
    agent = Agent("planner", "You are the PLANNER", model, ())
    assert agent.run("t", None, Tracer(), Budget(5)).text == "ok"
    messages: list[Message] = model.calls[-1][0]
    assert messages[-1].content.startswith("ERROR")


def test_parse_plan_and_review() -> None:
    plan, ok = parse_plan('Sure!\n{"summary": "s", "steps": [{"description": "d"}]}', "task")
    assert ok and plan.steps[0].description == "d"
    fallback, ok = parse_plan("I will just do it", "Fix the bug")
    assert not ok and fallback.steps[0].description == "Fix the bug"
    assert "1. d" in plan.render()
    assert parse_review('{"approved": true, "issues": []}').approved
    bad = parse_review("looks good to me")
    assert not bad.approved and "not valid JSON" in bad.issues[0]


def test_tool_spec_shape() -> None:
    spec = ToolSpec(name="a", description="b", parameters={"type": "object"})
    assert spec.model_dump() == {"name": "a", "description": "b", "parameters": {"type": "object"}}
