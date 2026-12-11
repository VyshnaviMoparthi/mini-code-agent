from __future__ import annotations

import json
from pathlib import Path

from minicode.cli import main
from minicode.config import Settings


def test_settings_from_env() -> None:
    s = Settings.from_env(
        {
            "MINICODE_MODEL": "qwen2.5-coder",
            "MINICODE_MAX_REVIEW_ROUNDS": "2",
            "OPENAI_API_KEY": "sk-x",
        }
    )
    assert (s.model, s.max_review_rounds, s.api_key) == ("qwen2.5-coder", 2, "sk-x")


def test_cli_eval_with_oracle_and_quality_gate(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MINICODE_RUNS_DIR", str(tmp_path / "runs"))
    out = tmp_path / "report.json"
    assert main(["eval", "--model", "oracle", "--only", "fix-pagination", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["solve_rate"] == 1.0
    assert "fix-pagination" in capsys.readouterr().out
    assert (
        main(
            [
                "eval",
                "--model",
                "oracle",
                "--only",
                "fix-pagination",
                "--out",
                str(out),
                "--min-solve-rate",
                "1.5",
            ]
        )
        == 2
    )
