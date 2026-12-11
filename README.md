# minicode — a mini Claude Code

[![CI](https://github.com/VyshnaviMoparthi/mini-code-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/VyshnaviMoparthi/mini-code-agent/actions/workflows/ci.yml)
[![CodeQL](https://github.com/VyshnaviMoparthi/mini-code-agent/actions/workflows/codeql.yml/badge.svg)](https://github.com/VyshnaviMoparthi/mini-code-agent/actions/workflows/codeql.yml)

A **multi-agent coding assistant**. Give it a task and a project folder. A **planner**
reads the code and writes a plan, a **researcher** pulls the team's conventions from
internal docs (RAG), a **coder** makes the change, and a **reviewer** checks it. The change
is only accepted when the real test suite passes **and** the reviewer approves.

All tools are served over the **Model Context Protocol (MCP)**, the same protocol
Claude Desktop and IDEs use, and every run is traced and can be **benchmarked** on tasks
with hidden tests.

```text
$ minicode run "Users say page 2 repeats the last item of page 1. Fix paginate." --workspace ./shop
✅ SUCCESS  (… s, … model calls, … tool calls, … tokens)

Plan
Summary: Fix the off-by-one start index in paginate and the page count rounding
Steps:
  1. Remove the -1 from the start index for pages after the first (files: pagination.py)
  2. Make page_count round up (files: pagination.py)
Done when:
  - tests/test_pagination.py passes

Round 1: tests passed, review approved
Files changed: pagination.py
Trace: .minicode/runs/20261211-142210-a81f3c.jsonl
```
*(Example of the output format. The plan, timings and token counts depend on the model.)*

## Architecture

```mermaid
flowchart TB
    U([Task + project folder]) --> O[Orchestrator]
    subgraph Agents
      P[Planner<br/>read-only tools]
      R[Researcher<br/>docs tools]
      C[Coder<br/>edit tools]
      V[Reviewer<br/>read + tests + docs]
    end
    O --> P --> R --> C
    C --> G{Test gate<br/>run by orchestrator}
    G --> V
    V -- issues or failing tests --> C
    V -- approved + tests green --> D([Result + trace])
    subgraph MCP["MCP servers (stdio, JSON-RPC)"]
      W[workspace<br/>list · read · search · write · replace · run_tests]
      K[knowledge<br/>search_docs · read_doc<br/>BM25 over the handbook]
    end
    H[ToolHub<br/>per-agent allowlists] --- MCP
    Agents <--> H
```

| Agent | Job | Tools it may use |
| --- | --- | --- |
| **Planner** | Explore the code, return a JSON plan (steps, files, acceptance) | `workspace__list_files`, `read_file`, `search_code` |
| **Researcher** | Find team rules that apply (error handling, logging, style) | `knowledge__*` |
| **Coder** | Implement the plan, run tests, fix failures | `workspace__*` |
| **Reviewer** | Check correctness and team rules, return a JSON verdict | read tools, `run_tests`, `knowledge__search_docs` |

## Design decisions

- **The test gate is not an agent.** The orchestrator runs the test suite itself after every
  coding round. An LLM can say "tests pass" when they don't; the exit code can't.
- **Agents can't edit tests.** The workspace server refuses writes to `tests/**`. Otherwise
  the cheapest way for a model to make tests pass is to change the tests.
- **Least privilege per agent.** Each agent sees and can call only its allowlisted tools. A
  planner that tries to write a file gets a refusal, not a silent success.
- **MCP instead of in-process functions.** Tools run in separate processes behind a standard
  protocol, so they are sandboxed from the agent, reusable from any MCP client, and new tool
  servers plug in without touching agent code.
- **Sandboxed workspace.** Every path is resolved and must stay inside the project (no `..`,
  no symlink escapes, no `.git`). The only command it runs is the test suite, with a timeout.
- **Budgets everywhere.** Per-agent step limits, a run-wide tool-call budget, a cap on review
  rounds, and truncated tool output keep a confused model from looping forever.
- **Graceful degradation.** If the planner's JSON is broken, a one-step plan is used. If the
  reviewer's JSON is broken, the round counts as not approved. Provider errors end the run
  with a clear status instead of a stack trace.

## Evaluation

`evals/tasks/` holds benchmark tasks. Each one has a starting repo, an instruction,
**hidden tests** the agents never see, and a reference solution.

| Task | Type | What the hidden tests check |
| --- | --- | --- |
| `fix-pagination` | Bug fix | No overlap or dropped items across all pages, page count rounds up |
| `reorder-quantity` | New feature | Formula, rounding up (handbook rule), input validation with `AppError` subclasses |
| `config-errors` | Refactor to standards | Specific exception, `raise ... from`, logging instead of `print`, no bare `except` |

A task counts as **solved only if the hidden tests pass**. `config-errors` shows why: its
visible tests already pass before any change, so only the hidden tests (and the handbook,
found through RAG) reveal what "done" means.

```bash
minicode eval                                   # your configured model
minicode eval --model gpt-4o --wandb-project minicode-evals
minicode eval --model oracle --min-solve-rate 1 # harness check, no API key (runs in CI)
```

Each run reports solve rate, review rounds, tool calls, tokens and time per task, writes
JSON, and logs a run plus a per-task table to **Weights & Biases** when you pass
`--wandb-project`. The **Model eval** GitHub Action runs the benchmark on demand for any
model.

The `oracle` model plays every role with the reference solution. It goes through the real
MCP servers, orchestrator, test gate and hidden tests, which proves the pipeline works
without spending tokens. It is a harness check, not a model score.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # set OPENAI_API_KEY, or point it at Ollama (below)

minicode run "Implement reorder_quantity as described in its docstring" \
  --workspace evals/tasks/reorder-quantity/repo
```

**Free and local with Ollama:**

```bash
ollama pull qwen2.5:7b
export MINICODE_BASE_URL=http://localhost:11434/v1 MINICODE_MODEL=qwen2.5:7b OPENAI_API_KEY=ollama
```

Tips for local models:
- Pick a model with good **tool calling** (for example `qwen2.5:7b`, `llama3.1:8b`, `qwen3:8b`).
  Models that write tool calls as JSON text are handled too: the agent loop recovers them,
  and a coder that answers without touching any tool gets one reminder.
- Raise Ollama's context window (the default is small and silently cuts long tool
  histories): set `OLLAMA_CONTEXT_LENGTH=16384` and restart Ollama.
- On a CPU-only laptop a task can take several minutes; the default request timeout is
  300 s (`MINICODE_HTTP_TIMEOUT_S`).

### Use the MCP servers from Claude Desktop or another MCP client

```json
{
  "mcpServers": {
    "workspace": { "command": "minicode", "args": ["serve", "workspace", "/path/to/project"] },
    "handbook":  { "command": "minicode", "args": ["serve", "knowledge", "/path/to/docs"] }
  }
}
```

## Traces

Every run writes `.minicode/runs/<run-id>.jsonl`: each model call (with token counts and
tool choices), each tool call (arguments, output, errors), the plan, every test gate and
review verdict. It's the first place to look when a run goes wrong.

## Project layout

```
src/minicode/
  agents/        tool-calling loop, roles and prompts, plan/review parsing
  mcp/           MCP server, stdio client, ToolHub with per-agent allowlists
  servers/       workspace (files + tests) and knowledge (handbook RAG) MCP servers
  llm/           OpenAI-compatible client with tool calling; scripted model for tests
  evals/         harness (hidden tests, metrics, W&B) and the oracle model
  orchestrator.py  plan → research → code ↔ test gate + review
  tracing.py     JSONL traces, token and tool-call counters
docs/handbook/   internal engineering docs used for RAG
evals/tasks/     benchmark tasks
tests/           unit + integration tests (real MCP subprocesses)
```

## Limitations and next steps

- Edits are whole-file writes or exact-snippet replacements. A diff/patch tool would scale
  better to large files.
- The handbook search is BM25. For a large docs set, swap in embeddings behind the same
  `search_docs` tool.
- Three benchmark tasks are enough to test the harness, not to rank models. Next: more tasks
  (multi-file changes, new modules), an LLM-as-judge score for code quality, and a
  test-writer agent.

## License

MIT
