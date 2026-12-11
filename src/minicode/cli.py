"""Command line interface.

minicode run "Fix the failing pagination test" --workspace ./my-project
minicode eval                           # all tasks with your configured model
minicode eval --model oracle            # check the harness without an API key
minicode serve workspace ./my-project   # expose a server to any MCP client
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from minicode.config import Settings
from minicode.evals import EvalTask, load_tasks, log_to_wandb, oracle_model, run_eval
from minicode.llm import ChatModel, build_model
from minicode.mcp import ToolHub
from minicode.orchestrator import Orchestrator, RunResult

DEFAULT_TASKS = Path(__file__).resolve().parents[2] / "evals" / "tasks"


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    settings = Settings.from_env()
    handler = {"run": _run, "eval": _eval, "serve": _serve}[args.cmd]
    return handler(args, settings)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="minicode", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the agent team on a task")
    run.add_argument("task")
    run.add_argument("--workspace", type=Path, default=Path("."))
    run.add_argument(
        "--protect",
        action="append",
        default=None,
        help="glob the agents may not edit (default: tests/**)",
    )
    run.add_argument("--json", action="store_true", help="print the full result as JSON")

    ev = sub.add_parser("eval", help="run the benchmark tasks and score them")
    ev.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    ev.add_argument("--only", action="append", default=None, help="task id (repeatable)")
    ev.add_argument(
        "--model",
        default=None,
        help="'oracle' to check the harness; otherwise overrides MINICODE_MODEL",
    )
    ev.add_argument("--min-solve-rate", type=float, default=0.0)
    ev.add_argument("--out", type=Path, default=Path(".minicode/eval-report.json"))
    ev.add_argument("--wandb-project", default=None, help="log results to this W&B project")

    serve = sub.add_parser("serve", help="run one MCP server on stdio")
    serve.add_argument("server", choices=["workspace", "knowledge"])
    serve.add_argument("path", type=Path, nargs="?", default=None)
    return parser


def _run(args: argparse.Namespace, settings: Settings) -> int:
    workspace = args.workspace.resolve()
    ws_cmd = ToolHub.python_server(
        "minicode.servers.workspace",
        str(workspace),
        "--test-timeout",
        str(settings.command_timeout_s),
    )
    for pattern in args.protect or []:
        ws_cmd += ["--protect", pattern]
    servers = {
        "workspace": ws_cmd,
        "knowledge": ToolHub.python_server("minicode.servers.knowledge", str(settings.docs_dir)),
    }
    with ToolHub.launch(servers) as hub:
        orchestrator = Orchestrator.build(
            settings, hub, build_model(settings), build_model(settings, planner=True)
        )
        result = orchestrator.run(args.task)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        _print_result(result)
    return 0 if result.status == "success" else 1


def _print_result(r: RunResult) -> None:
    icon = {"success": "✅", "failed": "❌", "error": "⚠️"}[r.status]
    print(
        f"{icon} {r.status.upper()}  ({r.elapsed_s}s, {r.model_calls} model calls, "
        f"{r.tool_calls} tool calls, {r.input_tokens + r.output_tokens} tokens)"
    )
    if r.plan:
        print("\nPlan\n" + r.plan.render())
    for rnd in r.rounds:
        verdict = "approved" if rnd.review.approved else "changes requested"
        print(
            f"\nRound {rnd.number}: tests {'passed' if rnd.tests.passed else 'FAILED'}, "
            f"review {verdict}"
        )
        for issue in rnd.review.issues:
            print(f"  - {issue}")
    if r.files_changed:
        print("\nFiles changed: " + ", ".join(r.files_changed))
    if r.error:
        print(f"\nReason: {r.error}")
    if r.trace_path:
        print(f"Trace: {r.trace_path}")


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    tasks = load_tasks(args.tasks, args.only)
    if args.model == "oracle":

        def factory(task: EvalTask) -> tuple[ChatModel, ChatModel]:
            model = oracle_model(task.instruction, task.solution_files)
            return model, model

        model_name = "oracle"
    else:
        if args.model:
            settings = settings.model_copy(update={"model": args.model})
        model_name = settings.model

        def factory(task: EvalTask) -> tuple[ChatModel, ChatModel]:
            return build_model(settings), build_model(settings, planner=True)

    report = run_eval(tasks, settings, factory, model_name=model_name)
    print(report.markdown())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nReport: {args.out}")
    if args.wandb_project:
        log_to_wandb(
            report,
            args.wandb_project,
            {
                "model": model_name,
                "tasks": len(tasks),
                **json.loads(settings.model_dump_json(exclude={"api_key"})),
            },
        )
    if report.solve_rate < args.min_solve_rate:
        print(f"solve rate {report.solve_rate:.2f} < {args.min_solve_rate:.2f}", file=sys.stderr)
        return 2
    return 0


def _serve(args: argparse.Namespace, settings: Settings) -> int:
    if args.server == "workspace":
        from minicode.servers.workspace import main as serve_workspace

        serve_workspace([str(args.path or Path("."))])
    else:
        from minicode.servers.knowledge import main as serve_knowledge

        serve_knowledge([str(args.path or settings.docs_dir)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
