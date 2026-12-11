from __future__ import annotations

import json
from pathlib import Path

from conftest import TASKS
from minicode.agents import build_team
from minicode.config import Settings
from minicode.evals import EvalTask, load_tasks, oracle_model, run_eval
from minicode.llm import ModelError, ModelReply, ScriptedModel
from minicode.mcp import ToolHub
from minicode.orchestrator import Orchestrator


def test_successful_run_through_real_mcp_servers(
    settings: Settings, hub: ToolHub, project: Path
) -> None:
    task = load_tasks(TASKS, ["fix-pagination"])[0]
    model = oracle_model(task.instruction, task.solution_files)
    result = Orchestrator.build(settings, hub, model, model).run(task.instruction)
    assert result.status == "success" and result.tests_passed
    assert result.plan_parsed and result.plan is not None
    assert result.files_changed == ["pagination.py"]
    assert "handbook" in result.rules
    assert len(result.rounds) == 1 and result.rounds[0].review.approved
    assert "return -(-total // size)" in (project / "pagination.py").read_text()
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    kinds = {e["kind"] for e in events}
    assert {"run_start", "model", "tool", "plan", "test_gate", "round", "run_end"} <= kinds


def test_failing_change_is_sent_back_then_rejected(settings: Settings, hub: ToolHub) -> None:
    # A team that never edits anything: tests keep failing, so every round is rejected.
    lazy = ScriptedModel(
        lambda m, t: ModelReply(
            content='{"approved": true, "issues": []}' if "REVIEWER" in m[0].content else "done"
        )
    )
    result = Orchestrator.build(settings, hub, lazy, lazy).run("Fix the pagination bug")
    assert result.status == "failed" and not result.tests_passed
    assert len(result.rounds) == settings.max_review_rounds
    assert "not accepted" in (result.error or "")
    assert not result.plan_parsed  # planner reply wasn't JSON, so the fallback plan was used
    second_coder_input = next(
        msgs[1].content for msgs, _ in lazy.calls[::-1] if "CODER" in msgs[0].content
    )
    assert "Tests are failing" in second_coder_input


def test_model_error_is_reported_not_raised(settings: Settings, hub: ToolHub) -> None:
    def boom(messages, tools):
        raise ModelError("provider down")

    model = ScriptedModel(boom)
    result = Orchestrator(build_team(model, model, 5), hub).run("anything")
    assert result.status == "error" and "provider down" in (result.error or "")


def test_tool_budget_stops_runaway_runs(settings: Settings, hub: ToolHub) -> None:
    from minicode.llm import ToolCall

    spin = ScriptedModel(
        lambda m, t: ModelReply(
            tool_calls=[ToolCall(id="1", name="workspace__list_files", arguments={})]
        )
    )
    result = Orchestrator(build_team(spin, spin, 50), hub, max_tool_calls=5).run("x")
    assert result.status == "failed" and "budget" in (result.error or "")


def test_eval_harness_scores_with_hidden_tests(settings: Settings) -> None:
    tasks = load_tasks(TASKS)
    assert {t.id for t in tasks} == {"fix-pagination", "reorder-quantity", "config-errors"}

    def oracle(task: EvalTask):
        m = oracle_model(task.instruction, task.solution_files)
        return m, m

    report = run_eval(tasks, settings, oracle, model_name="oracle")
    assert report.solve_rate == 1.0 and report.plan_parse_rate == 1.0
    assert "✅" in report.markdown()

    noop = ScriptedModel(
        lambda m, t: ModelReply(
            content='{"approved": true, "issues": []}' if "REVIEWER" in m[0].content else "ok"
        )
    )
    lazy_report = run_eval(tasks, settings, lambda task: (noop, noop), model_name="noop")
    # config-errors' visible tests already pass, but the hidden tests still catch it
    assert lazy_report.solve_rate == 0.0
    config = next(s for s in lazy_report.scores if s.task_id == "config-errors")
    assert config.visible_tests_passed and not config.solved
