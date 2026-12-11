"""Workspace MCP server: read, search and edit files in one project folder, and run its tests.

Safety:
- Every path is resolved and must stay inside the workspace root (no `..`, no symlink escapes).
- `.git`, virtualenvs and caches are hidden and read-only.
- Protected globs (by default `tests/**`) cannot be written, so an agent can't make tests
  pass by editing the tests.
- Only one command can run: the project's test suite, with a timeout.

Run:  python -m minicode.servers.workspace /path/to/project [--protect "tests/**"]
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from minicode.mcp.server import MCPServer, ToolFailure

HIDDEN_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".minicode",
    }
)
MAX_READ_LINES = 400
MAX_FILE_BYTES = 512 * 1024
MAX_TEST_OUTPUT = 6000


class Workspace:
    def __init__(self, root: Path, protect: list[str] | None = None) -> None:
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace root {self.root} is not a directory")
        self.protect = protect if protect is not None else ["tests/**", "tests/*"]
        self.written: list[str] = []

    def resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and not path.is_relative_to(self.root):
            raise ToolFailure(f"{rel!r} is outside the workspace")
        parts = path.relative_to(self.root).parts
        if any(p in HIDDEN_DIRS for p in parts):
            raise ToolFailure(f"{rel!r} is in a hidden folder")
        return path

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def is_protected(self, rel: str) -> bool:
        return any(fnmatch.fnmatch(rel, pattern) for pattern in self.protect)

    def files(self, start: Path) -> list[Path]:
        out: list[Path] = []
        for path in sorted(start.rglob("*")):
            parts = path.relative_to(self.root).parts
            if path.is_file() and not any(p in HIDDEN_DIRS for p in parts):
                out.append(path)
        return out

    def read_text(self, path: Path) -> str:
        if not path.is_file():
            raise ToolFailure(f"{self.rel(path)} does not exist")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ToolFailure(f"{self.rel(path)} is too large to read")
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolFailure(f"{self.rel(path)} is not a text file") from exc

    def write_text(self, rel: str, content: str) -> Path:
        path = self.resolve(rel)
        if self.is_protected(self.rel(path)):
            raise ToolFailure(f"{rel} is protected and cannot be changed")
        if len(content.encode()) > MAX_FILE_BYTES:
            raise ToolFailure("content is too large")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        name = self.rel(path)
        if name not in self.written:
            self.written.append(name)
        return path


# ----- tool inputs -----
class ListFilesIn(BaseModel):
    path: str = Field(default=".", description="Folder to list, relative to the project root")
    pattern: str = Field(default="*", description="Glob on the file name, e.g. *.py")
    max_results: int = Field(default=200, ge=1, le=1000)


class ReadFileIn(BaseModel):
    path: str = Field(description="File path relative to the project root")
    start_line: int = Field(default=1, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class SearchIn(BaseModel):
    query: str = Field(min_length=1, description="Text or regular expression to find")
    glob: str = Field(default="*.py", description="Only search files whose name matches")
    regex: bool = False
    max_results: int = Field(default=50, ge=1, le=500)


class WriteFileIn(BaseModel):
    path: str
    content: str = Field(description="The complete new file content")


class ReplaceIn(BaseModel):
    path: str
    old: str = Field(min_length=1, description="Exact text to replace; must appear exactly once")
    new: str


class RunTestsIn(BaseModel):
    target: str = Field(
        default="", description="Optional test path or node id, e.g. tests/test_x.py"
    )
    keyword: str | None = Field(default=None, description="Optional pytest -k expression")


def build_server(ws: Workspace, *, test_timeout_s: float = 120.0) -> MCPServer:
    server = MCPServer("workspace")

    @server.tool("list_files", "List project files (recursively) under a folder.", ListFilesIn)
    def list_files(args: ListFilesIn) -> str:
        start = ws.resolve(args.path)
        if not start.is_dir():
            raise ToolFailure(f"{args.path!r} is not a folder")
        names = [ws.rel(p) for p in ws.files(start) if fnmatch.fnmatch(p.name, args.pattern)]
        more = len(names) - args.max_results
        listing = "\n".join(names[: args.max_results]) or "(no files)"
        return listing + (f"\n...and {more} more" if more > 0 else "")

    @server.tool("read_file", "Read a text file with line numbers.", ReadFileIn)
    def read_file(args: ReadFileIn) -> str:
        path = ws.resolve(args.path)
        lines = ws.read_text(path).splitlines()
        end = min(args.end_line or len(lines), len(lines), args.start_line + MAX_READ_LINES - 1)
        body = "\n".join(f"{n:>5} | {lines[n - 1]}" for n in range(args.start_line, end + 1))
        note = f"\n...({len(lines) - end} more lines)" if end < len(lines) else ""
        return f"{ws.rel(path)} ({len(lines)} lines)\n{body}{note}"

    @server.tool(
        "search_code", "Search project files for text and return matching lines.", SearchIn
    )
    def search_code(args: SearchIn) -> str:
        try:
            matcher = re.compile(args.query if args.regex else re.escape(args.query), re.IGNORECASE)
        except re.error as exc:
            raise ToolFailure(f"invalid regex: {exc}") from exc
        hits: list[str] = []
        for path in ws.files(ws.root):
            if not fnmatch.fnmatch(path.name, args.glob) or path.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for n, line in enumerate(text.splitlines(), start=1):
                if matcher.search(line):
                    hits.append(f"{ws.rel(path)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= args.max_results:
                        return "\n".join(hits) + "\n...(more results not shown)"
        return "\n".join(hits) or "no matches"

    @server.tool("write_file", "Create or overwrite a file with the full new content.", WriteFileIn)
    def write_file(args: WriteFileIn) -> str:
        path = ws.write_text(args.path, args.content)
        return f"wrote {ws.rel(path)} ({len(args.content.splitlines())} lines)"

    @server.tool(
        "replace_in_file",
        "Replace one exact, unique snippet in a file. Prefer this over write_file for small edits.",
        ReplaceIn,
    )
    def replace_in_file(args: ReplaceIn) -> str:
        path = ws.resolve(args.path)
        text = ws.read_text(path)
        count = text.count(args.old)
        if count != 1:
            raise ToolFailure(
                f"`old` must match exactly once, but it matched {count} times; "
                "include more surrounding lines"
            )
        ws.write_text(args.path, text.replace(args.old, args.new))
        return f"edited {ws.rel(path)}"

    @server.tool("run_tests", "Run the project's pytest suite and return the summary.", RunTestsIn)
    def run_tests(args: RunTestsIn) -> dict[str, object]:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header"]
        if args.target:
            ws.resolve(args.target.split("::")[0])  # keep targets inside the workspace
            cmd.append(args.target)
        if args.keyword:
            cmd += ["-k", args.keyword]
        try:
            proc = subprocess.run(
                cmd,
                cwd=ws.root,
                capture_output=True,
                text=True,
                timeout=test_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolFailure(f"tests timed out after {test_timeout_s}s") from exc
        output = (proc.stdout + proc.stderr).strip()
        if len(output) > MAX_TEST_OUTPUT:
            output = "...(earlier output cut)\n" + output[-MAX_TEST_OUTPUT:]
        return {"passed": proc.returncode == 0, "exit_code": proc.returncode, "output": output}

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="minicode workspace MCP server")
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--protect",
        action="append",
        default=None,
        help="glob of files the agent may not write (repeatable)",
    )
    parser.add_argument("--test-timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    ws = Workspace(args.root, protect=args.protect)
    build_server(ws, test_timeout_s=args.test_timeout).serve_stdio()


if __name__ == "__main__":
    main()
