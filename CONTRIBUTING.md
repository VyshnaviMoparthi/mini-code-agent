# Contributing

Short-lived branches, pull requests, green checks, then squash-merge into `main`.

1. **Branch from `main`**: `feat/…`, `fix/…`, `docs/…`, `ci/…`.
2. **Use Conventional Commits** for commit messages and the PR title
   (`feat(agents): add a test-writer agent`). The PR title check enforces it.
3. **Run the checks locally**:
   ```bash
   pip install -e ".[dev]" pre-commit && pre-commit install
   make check        # lint + mypy + tests + oracle eval
   ```
4. **Open a PR** and fill in the template. CI runs lint, mypy, tests on Python 3.11
   and 3.12, the oracle eval through the real MCP servers, and CodeQL.
5. **Changing prompts or agent logic?** Run the real-model benchmark (Actions → Model
   eval → Run workflow) and paste the solve rate before and after into the PR.

## Adding a benchmark task

Create `evals/tasks/<id>/` with `task.json`, `repo/` (the starting project, including
its visible tests and a `pytest.ini`), `hidden_tests/` and `solution/`. Check that the
hidden tests **fail** on `repo/` and **pass** with `solution/` copied in, then run
`make eval-oracle`.
