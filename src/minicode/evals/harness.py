"""Evaluation harness: run the agent team on benchmark tasks and score the results.

Each task folder has:
  task.json      {"id", "kind", "instruction"}
  repo/          the starting project (the agent works on a fresh copy)
  hidden_tests/  tests the agent never sees, copied in only after the run
  solution/      a reference fix (used by the `oracle` model to check the harness itself)

A task is SOLVED only if the hidden tests pass. Visible tests passing is not enough,
which catches agents that game the tests or ignore the handbook.

Metrics are printed, written to JSON, and logged to Weights & Biases when available.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from minicode.config import Settings
from minicode.llm import ChatModel
from minicode.mcp import ToolHub
from minicode.orchestrator import Orchestrator, RunResult

logger = logging.getLogger(__name__)

ModelFactory = Callable[["EvalTask"], tuple[ChatModel, ChatModel]]


class EvalTask(BaseModel):
    id: str
    kind: str
    instruction: str
    path: Path

    @property
    def solution_files(self) -> dict[str, str]:
        folder = self.path / "solution"
        return {
            p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }


class TaskScore(BaseModel):
    task_id: str
    kind: str
    solved: bool
    status: str
    visible_tests_passed: bool
    hidden_tests_output: str
    rounds: int
    plan_parsed: bool
    model_calls: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int
    elapsed_s: float
    error: str | None = None


class EvalReport(BaseModel):
    model: str
    n_tasks: int
    solve_rate: float
    avg_rounds: float
    avg_tool_calls: float
    avg_tokens: float
    avg_seconds: float
    plan_parse_rate: float
    scores: list[TaskScore]

    def markdown(self) -> str:
        rows = [
            "| Task | Kind | Solved | Rounds | Tool calls | Tokens | Seconds |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for s in self.scores:
            rows.append(
                f"| {s.task_id} | {s.kind} | {'✅' if s.solved else '❌'} | {s.rounds} | "
                f"{s.tool_calls} | {s.input_tokens + s.output_tokens} | {s.elapsed_s} |"
            )
        rows.append(
            f"\n**{self.model}** solved {self.solve_rate:.0%} of {self.n_tasks} tasks · "
            f"avg {self.avg_rounds:.1f} review rounds · {self.avg_tool_calls:.0f} tool calls"
        )
        return "\n".join(rows)


def load_tasks(root: Path, only: list[str] | None = None) -> list[EvalTask]:
    tasks = []
    for task_file in sorted(root.glob("*/task.json")):
        data = json.loads(task_file.read_text(encoding="utf-8"))
        task = EvalTask(**data, path=task_file.parent)
        if not only or task.id in only:
            tasks.append(task)
    return tasks


def run_eval(
    tasks: list[EvalTask],
    settings: Settings,
    model_factory: ModelFactory,
    *,
    model_name: str,
) -> EvalReport:
    if not tasks:
        raise ValueError("no evaluation tasks found")
    scores = [run_task(task, settings, model_factory) for task in tasks]
    n = len(scores)

    def avg(values: list[float]) -> float:
        return round(sum(values) / n, 2)

    return EvalReport(
        model=model_name,
        n_tasks=n,
        solve_rate=avg([float(s.solved) for s in scores]),
        avg_rounds=avg([float(s.rounds) for s in scores]),
        avg_tool_calls=avg([float(s.tool_calls) for s in scores]),
        avg_tokens=avg([float(s.input_tokens + s.output_tokens) for s in scores]),
        avg_seconds=avg([s.elapsed_s for s in scores]),
        plan_parse_rate=avg([float(s.plan_parsed) for s in scores]),
        scores=scores,
    )


def run_task(task: EvalTask, settings: Settings, model_factory: ModelFactory) -> TaskScore:
    with tempfile.TemporaryDirectory(prefix=f"minicode-{task.id}-") as tmp:
        workspace = Path(tmp) / "repo"
        shutil.copytree(task.path / "repo", workspace)
        servers = {
            "workspace": ToolHub.python_server(
                "minicode.servers.workspace",
                str(workspace),
                "--test-timeout",
                str(settings.command_timeout_s),
            ),
            "knowledge": ToolHub.python_server(
                "minicode.servers.knowledge", str(settings.docs_dir)
            ),
        }
        model, planner_model = model_factory(task)
        with ToolHub.launch(servers) as hub:
            orchestrator = Orchestrator.build(settings, hub, model, planner_model)
            result = orchestrator.run(task.instruction)
        hidden_ok, hidden_out = _hidden_tests(task, workspace, settings.command_timeout_s)
    logger.info("task %s: solved=%s status=%s", task.id, hidden_ok, result.status)
    return _score(task, result, hidden_ok, hidden_out)


def _hidden_tests(task: EvalTask, workspace: Path, timeout_s: float) -> tuple[bool, str]:
    shutil.copytree(task.path / "hidden_tests", workspace / "hidden_tests", dirs_exist_ok=True)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "hidden_tests"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "hidden tests timed out"
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]


def _score(task: EvalTask, r: RunResult, hidden_ok: bool, hidden_out: str) -> TaskScore:
    return TaskScore(
        task_id=task.id,
        kind=task.kind,
        solved=hidden_ok,
        status=r.status,
        visible_tests_passed=r.tests_passed,
        hidden_tests_output=hidden_out,
        rounds=len(r.rounds),
        plan_parsed=r.plan_parsed,
        model_calls=r.model_calls,
        tool_calls=r.tool_calls,
        tool_errors=r.tool_errors,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        elapsed_s=r.elapsed_s,
        error=r.error,
    )


def log_to_wandb(report: EvalReport, project: str, config: dict[str, Any]) -> bool:
    """Log the report to Weights & Biases. Returns False when wandb isn't installed."""
    try:
        import wandb
    except ImportError:
        logger.warning("wandb is not installed; run `pip install minicode[wandb]` to log runs")
        return False
    run = wandb.init(project=project, config=config, job_type="eval")
    table = wandb.Table(columns=list(TaskScore.model_fields))
    for score in report.scores:
        table.add_data(*score.model_dump().values())
    run.log(
        {
            "solve_rate": report.solve_rate,
            "avg_rounds": report.avg_rounds,
            "avg_tool_calls": report.avg_tool_calls,
            "avg_tokens": report.avg_tokens,
            "avg_seconds": report.avg_seconds,
            "plan_parse_rate": report.plan_parse_rate,
            "tasks": table,
        }
    )
    run.finish()
    return True
