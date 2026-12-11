from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import DOCS
from minicode.servers import knowledge, workspace


def tools(project: Path) -> tuple[workspace.Workspace, dict]:
    ws = workspace.Workspace(project)
    server = workspace.build_server(ws, test_timeout_s=60)

    def run(name: str, **arguments: object) -> tuple[str, bool]:
        response = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert response is not None
        result = response["result"]
        return result["content"][0]["text"], result["isError"]

    return ws, {"run": run}


def test_read_list_and_search(project: Path) -> None:
    _, t = tools(project)
    text, err = t["run"]("read_file", path="pagination.py", start_line=4, end_line=5)
    assert not err and "    4 | def paginate" in text and "    6 |" not in text
    listing, _ = t["run"]("list_files", pattern="*.py")
    assert "pagination.py" in listing and "tests/test_pagination.py" in listing
    hits, _ = t["run"]("search_code", query="def page_count")
    assert hits.startswith("pagination.py:")
    assert t["run"]("search_code", query="zzz-not-here")[0] == "no matches"
    assert t["run"]("search_code", query="(", regex=True)[1]  # bad regex is a tool error


@pytest.mark.parametrize("path", ["../outside.py", "/etc/passwd", ".git/config"])
def test_paths_cannot_escape_the_workspace(project: Path, path: str) -> None:
    _, t = tools(project)
    _, err = t["run"]("write_file", path=path, content="x")
    assert err
    assert not (project.parent / "outside.py").exists()


def test_symlink_escape_is_blocked(project: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    (project / "link.txt").symlink_to(secret)
    _, t = tools(project)
    text, err = t["run"]("read_file", path="link.txt")
    assert err and "top secret" not in text


def test_tests_are_protected(project: Path) -> None:
    _, t = tools(project)
    text, err = t["run"]("write_file", path="tests/test_pagination.py", content="")
    assert err and "protected" in text
    assert "def test_first_page" in (project / "tests" / "test_pagination.py").read_text()


def test_replace_in_file_needs_a_unique_match(project: Path) -> None:
    ws, t = tools(project)
    text, err = t["run"]("replace_in_file", path="pagination.py", old='"""', new="'''")
    assert err and "matched" in text
    _, err = t["run"](
        "replace_in_file",
        path="pagination.py",
        old="return total // size",
        new="return -(-total // size)",
    )
    assert not err
    assert ws.written == ["pagination.py"]


def test_run_tests_reports_pass_and_fail(project: Path) -> None:
    _, t = tools(project)
    before = json.loads(t["run"]("run_tests")[0])
    assert before["passed"] is False and "1 failed" in before["output"]
    t["run"](
        "replace_in_file",
        path="pagination.py",
        old="start = (page - 1) * size - 1 if page > 1 else 0",
        new="start = (page - 1) * size",
    )
    after = json.loads(t["run"]("run_tests", target="tests/test_pagination.py")[0])
    assert after["passed"] is True
    assert t["run"]("run_tests", target="../elsewhere")[1]


def test_knowledge_search_and_read() -> None:
    server = knowledge.build_server(DOCS)

    def run(tool: str, **arguments: object) -> tuple[str, bool]:
        r = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )["result"]
        return r["content"][0]["text"], r["isError"]

    text, _ = run("search_docs", query="which exception class should I raise", top_k=1)
    assert text.startswith("[error-handling.md")
    assert "round **up**" in run("search_docs", query="fractional items rounding")[0]
    assert run("search_docs", query="kubernetes helm")[0].startswith("No matching")
    assert "Logging" in run("read_doc", name="logging.md")[0]
    assert run("read_doc", name="../../pyproject.toml")[1]


def test_sections_are_split_by_heading() -> None:
    sections = knowledge.load_sections(DOCS)
    assert any(s.heading == "Logging › Levels" for s in sections)
