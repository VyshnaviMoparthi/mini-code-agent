"""The tool-calling loop shared by every agent.

model reply -> (tool calls? run them through the hub, append results, repeat) -> final text

Guards: an agent only sees and can only call tools on its allowlist, steps are capped per
agent, and a run-wide tool-call budget stops runaway loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from minicode.llm.base import ChatModel, Message
from minicode.mcp.hub import ToolHub
from minicode.tracing import Tracer

EDIT_TOOLS = ("workspace__write_file", "workspace__replace_in_file")


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    max_tool_calls: int
    used: int = 0

    def spend(self) -> None:
        self.used += 1
        if self.used > self.max_tool_calls:
            raise BudgetExceeded(f"tool-call budget of {self.max_tool_calls} used up")


@dataclass
class AgentRun:
    agent: str
    text: str
    steps: int
    tool_calls: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    finished: bool = True  # False when the step limit was hit before a final answer


@dataclass
class Agent:
    name: str
    system_prompt: str
    model: ChatModel
    allowed_tools: tuple[str, ...] = ()
    max_steps: int = 12

    def run(self, task: str, hub: ToolHub | None, tracer: Tracer, budget: Budget) -> AgentRun:
        tools = hub.specs(self.allowed_tools) if hub and self.allowed_tools else []
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]
        called: list[str] = []
        edited: list[str] = []
        for step in range(1, self.max_steps + 1):
            reply = self.model.complete(messages, tools)
            tracer.add_usage(reply.usage)
            tracer.event(
                "model",
                self.name,
                step=step,
                content=reply.content[:2000],
                tool_calls=[c.name for c in reply.tool_calls],
                input_tokens=reply.usage.input_tokens,
                output_tokens=reply.usage.output_tokens,
            )
            if not reply.tool_calls:
                return AgentRun(self.name, reply.content.strip(), step, called, edited)

            messages.append(
                Message(role="assistant", content=reply.content, tool_calls=reply.tool_calls)
            )
            for call in reply.tool_calls:
                budget.spend()
                called.append(call.name)
                if hub is None:
                    text, is_error = "no tools are available", True
                else:
                    out = hub.call(call.name, call.arguments, self.allowed_tools)
                    text, is_error = out.text, out.is_error
                tracer.event(
                    "tool",
                    self.name,
                    tool=call.name,
                    arguments=call.arguments,
                    is_error=is_error,
                    output=text[:2000],
                )
                path = call.arguments.get("path")
                if (
                    call.name in EDIT_TOOLS
                    and not is_error
                    and isinstance(path, str)
                    and path not in edited
                ):
                    edited.append(path)
                content = f"ERROR: {text}" if is_error else text
                messages.append(
                    Message(role="tool", content=content, tool_call_id=call.id, name=call.name)
                )
        return AgentRun(
            self.name,
            "Stopped: step limit reached before a final answer.",
            self.max_steps,
            called,
            edited,
            finished=False,
        )
