"""Run tracing: every model call and tool call is written as one JSON line.

The trace is the "how did it get there" record for debugging and evaluation: open the
JSONL file to replay what each agent saw, decided and did.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from minicode.llm.base import Usage


class Tracer:
    def __init__(self, directory: Path | None = None, run_id: str | None = None) -> None:
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.path: Path | None = None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"{self.run_id}.jsonl"
        self.usage = Usage()
        self.model_calls = 0
        self.tool_calls = 0
        self.tool_errors = 0
        self._start = time.perf_counter()

    def event(self, kind: str, agent: str, **data: Any) -> None:
        if kind == "model":
            self.model_calls += 1
        elif kind == "tool":
            self.tool_calls += 1
            self.tool_errors += int(bool(data.get("is_error")))
        if self.path is not None:
            record = {
                "t": round(time.perf_counter() - self._start, 3),
                "kind": kind,
                "agent": agent,
                **data,
            }
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")

    def add_usage(self, usage: Usage) -> None:
        self.usage = self.usage + usage

    @property
    def elapsed_s(self) -> float:
        return round(time.perf_counter() - self._start, 2)
