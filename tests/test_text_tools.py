from __future__ import annotations

from minicode.agents import Agent, Budget
from minicode.llm import ModelReply, ScriptedModel, ToolCall
from minicode.llm.text_tools import extract_text_tool_calls, resolve_tool_name
from minicode.tracing import Tracer
from test_agents_and_hub import make_hub

TOOLS = ["workspace__read_file", "workspace__write_file", "knowledge__search_docs"]


def test_resolve_tool_name() -> None:
    assert resolve_tool_name("workspace__read_file", TOOLS) == "workspace__read_file"
    assert resolve_tool_name("read_file", TOOLS) == "workspace__read_file"
    assert resolve_tool_name("delete_everything", TOOLS) is None


def test_extracts_json_tool_calls_from_text() -> None:
    text = (
        "I'll read the file first.\n```json\n"
        '{"name": "read_file", "arguments": {"path": "pagination.py"}}\n```'
    )
    calls = extract_text_tool_calls(text, TOOLS)
    assert [(c.name, c.arguments) for c in calls] == [
        ("workspace__read_file", {"path": "pagination.py"})
    ]


def test_extracts_lists_openai_shape_and_string_arguments() -> None:
    text = (
        '[{"type": "function", "function": {"name": "workspace__write_file", '
        '"arguments": "{\\"path\\": \\"a.py\\", \\"content\\": \\"x\\"}"}}, '
        '{"name": "search_docs", "parameters": {"query": "logging"}}]'
    )
    calls = extract_text_tool_calls(text, TOOLS)
    assert [c.name for c in calls] == ["workspace__write_file", "knowledge__search_docs"]
    assert calls[0].arguments == {"path": "a.py", "content": "x"}


def test_ordinary_json_is_not_a_tool_call() -> None:
    assert extract_text_tool_calls('{"approved": true, "issues": []}', TOOLS) == []
    assert extract_text_tool_calls('{"name": "unknown_tool", "arguments": {}}', TOOLS) == []
    assert extract_text_tool_calls("no json here", TOOLS) == []
    assert extract_text_tool_calls('{"name": "read_file", "arguments": "{bad"}', TOOLS) == []


def test_agent_runs_text_tool_calls_and_unprefixed_native_names() -> None:
    hub, ws, _ = make_hub()
    replies = [
        ModelReply(content='{"name": "read_file", "arguments": {"path": "a.py"}}'),
        ModelReply(
            tool_calls=[
                ToolCall(id="n1", name="write_file", arguments={"path": "a.py", "content": "x"})
            ]
        ),
        ModelReply(content="done"),
    ]
    model = ScriptedModel(lambda m, t: replies.pop(0))
    run = Agent("coder", "CODER", model, ("workspace__*",)).run("t", hub, Tracer(), Budget(10))
    assert run.text == "done"
    assert ws.calls == [
        ("read_file", {"path": "a.py"}),
        ("write_file", {"path": "a.py", "content": "x"}),
    ]
    assert run.edited_files == ["a.py"]


def test_coder_is_nudged_once_when_it_skips_tools() -> None:
    hub, ws, _ = make_hub()
    replies = [
        ModelReply(content="You should change line 6."),
        ModelReply(
            tool_calls=[ToolCall(id="1", name="workspace__read_file", arguments={"path": "a.py"})]
        ),
        ModelReply(content="done"),
    ]
    model = ScriptedModel(lambda m, t: replies.pop(0))
    agent = Agent("coder", "CODER", model, ("workspace__*",), require_tool_use=True)
    run = agent.run("t", hub, Tracer(), Budget(10))
    assert run.text == "done" and ws.calls
    assert "have not used any tools" in model.calls[1][0][-1].content

    # Only one nudge: a model that never uses tools still finishes.
    stubborn = ScriptedModel(lambda m, t: ModelReply(content="no"))
    agent = Agent("coder", "CODER", stubborn, ("workspace__*",), require_tool_use=True)
    assert agent.run("t", hub, Tracer(), Budget(10)).steps == 2
