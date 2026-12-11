"""Knowledge MCP server: RAG over the team's internal engineering docs.

Each markdown file is split into sections at `##` headings, and sections are ranked with
BM25. The coding agents use this to follow team conventions (error handling, logging,
naming...) that are not visible in the code they are editing.

Run:  python -m minicode.servers.knowledge docs/handbook
"""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from minicode.mcp.server import MCPServer, ToolFailure

_WORD = re.compile(r"[a-z0-9_]+")
_STOP_WORDS = (
    "a an and are as at be by for from how i in is it of on or should the to we what when "
    "with you your do does"
)
_STOP = frozenset(_STOP_WORDS.split())


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Section:
    doc: str
    heading: str
    text: str


def load_sections(docs_dir: Path) -> list[Section]:
    sections: list[Section] = []
    for path in sorted(docs_dir.glob("*.md")):
        title = path.stem
        heading = title
        buf: list[str] = []

        def flush(h: str, lines: list[str], doc: str) -> None:
            body = "\n".join(lines).strip()
            if body:
                sections.append(Section(doc, h, body))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                heading = title
            elif line.startswith("## "):
                flush(heading, buf, path.name)
                heading, buf = f"{title} › {line[3:].strip()}", []
            else:
                buf.append(line)
        flush(heading, buf, path.name)
    return sections


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.len, strict=True):
            score = 0.0
            for term in set(query):
                freq = tf.get(term, 0)
                if freq:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg or 1))
                    score += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
            out.append(score)
        return out


class SearchDocsIn(BaseModel):
    query: str = Field(min_length=1, description="What you want to know, in plain words")
    top_k: int = Field(default=3, ge=1, le=8)


class ReadDocIn(BaseModel):
    name: str = Field(description="Doc file name, e.g. error-handling.md")


def build_server(docs_dir: Path) -> MCPServer:
    sections = load_sections(docs_dir)
    index = BM25([tokenize(f"{s.heading} {s.text}") for s in sections])
    server = MCPServer("knowledge")

    @server.tool(
        "search_docs",
        "Search the team's engineering handbook (coding standards, conventions, how-tos).",
        SearchDocsIn,
    )
    def search_docs(args: SearchDocsIn) -> str:
        scores = index.scores(tokenize(args.query))
        ranked = sorted(range(len(sections)), key=lambda i: -scores[i])
        hits = [sections[i] for i in ranked[: args.top_k] if scores[i] > 0]
        if not hits:
            return "No matching guidance in the handbook."
        return "\n\n".join(f"[{s.doc} — {s.heading}]\n{s.text}" for s in hits)

    @server.tool("read_doc", "Read one handbook document in full.", ReadDocIn)
    def read_doc(args: ReadDocIn) -> str:
        path = (docs_dir / args.name).resolve()
        if path.parent != docs_dir.resolve() or path.suffix != ".md" or not path.is_file():
            names = ", ".join(sorted(p.name for p in docs_dir.glob("*.md")))
            raise ToolFailure(f"unknown doc {args.name!r}; available: {names}")
        return path.read_text(encoding="utf-8")

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="minicode knowledge MCP server")
    parser.add_argument("docs_dir", type=Path)
    args = parser.parse_args(argv)
    build_server(args.docs_dir).serve_stdio()


if __name__ == "__main__":
    main()
