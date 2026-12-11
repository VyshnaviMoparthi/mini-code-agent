from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from minicode.config import Settings
from minicode.mcp import ToolHub

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "evals" / "tasks"
DOCS = ROOT / "docs" / "handbook"

# MCP servers run as subprocesses; make sure they can import the package from src/.
_src = str(ROOT / "src")
if _src not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_src, os.environ.get("PYTHONPATH")) if p)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        docs_dir=DOCS, runs_dir=tmp_path / "runs", max_review_rounds=2, command_timeout_s=60
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A fresh copy of the fix-pagination task repo."""
    dest = tmp_path / "project"
    shutil.copytree(TASKS / "fix-pagination" / "repo", dest)
    return dest


@pytest.fixture
def hub(project: Path) -> Iterator[ToolHub]:
    servers = {
        "workspace": ToolHub.python_server("minicode.servers.workspace", str(project)),
        "knowledge": ToolHub.python_server("minicode.servers.knowledge", str(DOCS)),
    }
    with ToolHub.launch(servers) as h:
        yield h
