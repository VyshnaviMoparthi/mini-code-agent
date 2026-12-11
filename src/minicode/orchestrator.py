"""Orchestrator: plan -> research -> (code -> test gate -> review) loop -> result.

The test gate is run by the orchestrator itself, not by an agent: a change is only
accepted when the real test suite passes AND the reviewer approves. Failed rounds feed
the test output and the reviewer's issues back to the coder.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from minicode.agents import Agent, Budget, BudgetExceeded, Plan, Review, parse_plan, parse_review
from minicode.agents.roles import build_team
from minicode.config import Settings
from minicode.llm import ChatModel, ModelError, build_model
from minicode.mcp import MCPError, ToolHub
from minicode.tracing import Tracer

logger = logging.getLogger(__name__)

TEST_TOOL = "workspace__run_tests"


class TestRun(BaseModel):
    passed: bool
    output: str


class Round(BaseModel):
    number: int
    coder_summary: str
    edited_files: list[str]
    tests: TestRun
    review: Review


class RunResult(BaseModel):
    run_id: str
    task: str
    status: Literal["success", "failed", "error"]
    plan: Plan | None = None
    plan_parsed: bool = False
    rules: str = ""
    rounds: list[Round] = Field(default_factory=list)
    files_changed: list[str] = Field(default_factory=list)
    tests_passed: bool = False
    error: str | None = None
    model_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    trace_path: str | None = None


class Orchestrator:
    def __init__(
        self,
        team: dict[str, Agent],
        hub: ToolHub,
        *,
        max_review_rounds: int = 3,
        max_tool_calls: int = 80,
        runs_dir: Path | None = None,
    ) -> None:
        self.team = team
        self.hub = hub
        self.max_review_rounds = max_review_rounds
        self.max_tool_calls = max_tool_calls
        self.runs_dir = runs_dir

    @classmethod
    def build(
        cls,
        settings: Settings,
        hub: ToolHub,
        model: ChatModel | None = None,
        planner_model: ChatModel | None = None,
    ) -> Orchestrator:
        model = model or build_model(settings)
        team = build_team(model, planner_model or model, settings.max_agent_steps)
        return cls(
            team,
            hub,
            max_review_rounds=settings.max_review_rounds,
            max_tool_calls=settings.max_total_tool_calls,
            runs_dir=settings.runs_dir,
        )

    def run(self, task: str) -> RunResult:
        tracer = Tracer(self.runs_dir)
        budget = Budget(self.max_tool_calls)
        result = RunResult(run_id=tracer.run_id, task=task, status="failed")
        tracer.event("run_start", "orchestrator", task=task)
        try:
            self._run(task, result, tracer, budget)
        except BudgetExceeded as exc:
            result.status, result.error = "failed", str(exc)
        except (ModelError, MCPError) as exc:
            logger.error("run failed: %s", exc)
            result.status, result.error = "error", f"{type(exc).__name__}: {exc}"

        result.model_calls = tracer.model_calls
        result.tool_calls = tracer.tool_calls
        result.tool_errors = tracer.tool_errors
        result.input_tokens = tracer.usage.input_tokens
        result.output_tokens = tracer.usage.output_tokens
        result.elapsed_s = tracer.elapsed_s
        result.trace_path = str(tracer.path) if tracer.path else None
        tracer.event(
            "run_end",
            "orchestrator",
            status=result.status,
            error=result.error,
            rounds=len(result.rounds),
            tests_passed=result.tests_passed,
        )
        return result

    def _run(self, task: str, result: RunResult, tracer: Tracer, budget: Budget) -> None:
        planner = self.team["planner"].run(f"Task:\n{task}", self.hub, tracer, budget)
        plan, ok = parse_plan(planner.text, task)
        result.plan, result.plan_parsed = plan, ok
        tracer.event("plan", "planner", plan=plan.model_dump(), parsed=ok)

        research = self.team["researcher"].run(
            f"Task:\n{task}\n\nPlan:\n{plan.render()}", self.hub, tracer, budget
        )
        result.rules = research.text

        brief = f"Task:\n{task}\n\nPlan:\n{plan.render()}\n\nTeam rules:\n{result.rules}"
        feedback = ""
        for number in range(1, self.max_review_rounds + 1):
            coder_input = brief + (
                f"\n\nFix these problems from the last review:\n{feedback}" if feedback else ""
            )
            coder = self.team["coder"].run(coder_input, self.hub, tracer, budget)
            for path in coder.edited_files:
                if path not in result.files_changed:
                    result.files_changed.append(path)

            tests = self._run_tests(tracer)
            review_input = (
                f"{brief}\n\nCoder's summary:\n{coder.text}\n\n"
                f"Files changed: {', '.join(result.files_changed) or 'none'}\n\n"
                f"Test result: {'PASSED' if tests.passed else 'FAILED'}\n{tests.output[-2000:]}"
            )
            reviewer = self.team["reviewer"].run(review_input, self.hub, tracer, budget)
            review = parse_review(reviewer.text)
            result.rounds.append(
                Round(
                    number=number,
                    coder_summary=coder.text,
                    edited_files=coder.edited_files,
                    tests=tests,
                    review=review,
                )
            )
            tracer.event(
                "round",
                "orchestrator",
                number=number,
                tests_passed=tests.passed,
                approved=review.approved,
                issues=review.issues,
            )
            result.tests_passed = tests.passed
            if tests.passed and review.approved:
                result.status = "success"
                return
            problems = list(review.issues)
            if not tests.passed:
                problems.insert(0, f"Tests are failing:\n{tests.output[-1500:]}")
            feedback = "\n".join(f"- {p}" for p in problems) or "- The reviewer did not approve."
        result.status = "failed"
        result.error = f"not accepted after {self.max_review_rounds} review round(s)"

    def _run_tests(self, tracer: Tracer) -> TestRun:
        out = self.hub.call(TEST_TOOL, {}, allow=[TEST_TOOL])
        if out.is_error:
            run = TestRun(passed=False, output=out.text)
        else:
            try:
                data = json.loads(out.text)
                run = TestRun(passed=bool(data["passed"]), output=str(data["output"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                run = TestRun(passed=False, output=out.text)
        tracer.event("test_gate", "orchestrator", passed=run.passed, output=run.output[-2000:])
        return run
