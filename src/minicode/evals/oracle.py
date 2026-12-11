"""Oracle model: plays every agent role with a known-good script for one eval task.

It goes through the real pipeline (MCP servers, tool hub, orchestrator, test gate,
hidden tests) but writes the reference solution instead of calling an LLM. CI uses it
to prove the harness and the plumbing work end to end, without an API key. Real model
scores come from running the same harness with `--model <name>`.
"""

from __future__ import annotations

import itertools
import json

from minicode.llm.base import Message, ModelReply, ToolCall, ToolSpec
from minicode.llm.scripted import ScriptedModel

_ids = itertools.count(1)


def _call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(id=f"call_{next(_ids)}", name=name, arguments=dict(arguments))


def oracle_model(task_instruction: str, solution: dict[str, str]) -> ScriptedModel:
    files = sorted(solution)

    def respond(messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        role = messages[0].content.split("\n", 1)[0]
        used_tools = any(m.role == "tool" for m in messages)

        if "PLANNER" in role:
            if not used_tools:
                return ModelReply(tool_calls=[_call("workspace__list_files")])
            plan = {
                "summary": task_instruction[:120],
                "steps": [{"description": f"Update {f}", "files": [f]} for f in files],
                "acceptance": ["all tests pass"],
            }
            return ModelReply(content=json.dumps(plan))

        if "RESEARCHER" in role:
            if not used_tools:
                return ModelReply(
                    tool_calls=[_call("knowledge__search_docs", query=task_instruction)]
                )
            return ModelReply(content="- Follow the handbook sections returned above.")

        if "CODER" in role:
            if not used_tools:
                return ModelReply(
                    tool_calls=[
                        _call("workspace__write_file", path=f, content=solution[f]) for f in files
                    ]
                )
            if not any(m.name == "workspace__run_tests" for m in messages if m.role == "tool"):
                return ModelReply(tool_calls=[_call("workspace__run_tests")])
            return ModelReply(content=f"Updated {', '.join(files)}. Tests pass.")

        if "REVIEWER" in role:
            if not used_tools:
                return ModelReply(tool_calls=[_call("workspace__run_tests")])
            return ModelReply(content=json.dumps({"approved": True, "issues": []}))

        return ModelReply(content="")

    return ScriptedModel(respond, name="oracle")
