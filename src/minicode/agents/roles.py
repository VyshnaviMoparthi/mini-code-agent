"""The four agents, their prompts, and which tools each one may use.

| Agent      | Job                                        | Tools                                 |
| ---------- | ------------------------------------------ | ------------------------------------- |
| planner    | read the code, write a step-by-step plan   | workspace: list / read / search       |
| researcher | find team conventions that apply           | knowledge: search / read              |
| coder      | make the change, check it with the tests   | workspace: all                        |
| reviewer   | review the diff against plan + conventions | workspace: read / search / run_tests, |
|            |                                            | knowledge: search                     |
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from minicode.agents.base import Agent
from minicode.llm.base import ChatModel

READ_TOOLS = ("workspace__list_files", "workspace__read_file", "workspace__search_code")

PLANNER_PROMPT = """You are the PLANNER in a team of coding agents.
Explore the project with your read-only tools, then write a short, concrete plan.

Reply with ONLY a JSON object:
{"summary": "<one sentence>",
 "steps": [{"description": "<what to change and where>", "files": ["path.py"]}],
 "acceptance": ["<how we will know it is done, e.g. a test that must pass>"]}

Keep it to 1-6 steps. Name real files you looked at. Do not write code."""

RESEARCHER_PROMPT = """You are the RESEARCHER in a team of coding agents.
Search the team handbook for conventions that apply to this task (error handling,
logging, naming, testing, style...). Reply with a short bullet list of the rules the
coder must follow, each with its source doc. If nothing applies, say "No specific rules"."""

CODER_PROMPT = """You are the CODER in a team of coding agents.
Implement the plan in the workspace. Read files before you change them. Prefer
replace_in_file for small edits and write_file for new files. Follow the team rules you
are given. You may not edit tests. Run the tests when you are done and fix failures.
Finish with a short summary of what you changed and the final test result."""

REVIEWER_PROMPT = """You are the REVIEWER in a team of coding agents.
Check the change against the task, the plan and the team rules. Read the changed files
and run the tests. Be strict about correctness and the team rules; ignore pure taste.

Reply with ONLY a JSON object:
{"approved": true|false, "issues": ["<specific problem and where>"]}
Approve only if the task is done, the tests pass and no team rule is broken."""


class PlanStep(BaseModel):
    description: str
    files: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    summary: str
    steps: list[PlanStep] = Field(min_length=1, max_length=10)
    acceptance: list[str] = Field(default_factory=list)

    def render(self) -> str:
        lines = [f"Summary: {self.summary}", "Steps:"]
        for i, step in enumerate(self.steps, start=1):
            files = f" (files: {', '.join(step.files)})" if step.files else ""
            lines.append(f"  {i}. {step.description}{files}")
        if self.acceptance:
            lines.append("Done when:")
            lines += [f"  - {a}" for a in self.acceptance]
        return "\n".join(lines)


class Review(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict[str, Any] | None:
    match = _JSON.search(text or "")
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_plan(text: str, task: str) -> tuple[Plan, bool]:
    """Returns (plan, parsed_ok). Falls back to a one-step plan so the run can continue."""
    data = parse_json(text)
    if data is not None:
        try:
            return Plan.model_validate(data), True
        except ValidationError:
            pass
    return Plan(summary=task[:200], steps=[PlanStep(description=task)]), False


def parse_review(text: str) -> Review:
    data = parse_json(text)
    if data is not None:
        try:
            return Review.model_validate(data)
        except ValidationError:
            pass
    return Review(approved=False, issues=["reviewer reply was not valid JSON"])


def build_team(model: ChatModel, planner_model: ChatModel, max_steps: int) -> dict[str, Agent]:
    return {
        "planner": Agent("planner", PLANNER_PROMPT, planner_model, READ_TOOLS, max_steps),
        "researcher": Agent("researcher", RESEARCHER_PROMPT, model, ("knowledge__*",), max_steps),
        "coder": Agent(
            "coder", CODER_PROMPT, model, ("workspace__*",), max_steps, require_tool_use=True
        ),
        "reviewer": Agent(
            "reviewer",
            REVIEWER_PROMPT,
            model,
            (*READ_TOOLS, "workspace__run_tests", "knowledge__search_docs"),
            max_steps,
        ),
    }
