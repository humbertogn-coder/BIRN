# Contributing

1. Work on a branch. Read `AGENTS.md` and the last entries of `docs/DECISIONS.md`.
2. Install with `python -m pip install -e ".[dev]"`.
3. Keep the change small and add a test with an independent reference.
4. Run before committing:

   ```bat
   python -m ruff check .
   python -m pytest -q tests/library
   python -m pytest -q
   ```

   The library tests take about one and a half minutes and the full suite about ten on two cores.
5. Update `CHANGELOG.md`, and `docs/API.md` if a signature changed. Code blocks in `README.md` and
   `docs/QUICKSTART.md` are executed by the tests.

Write code, comments and documents in English. Report failures and negative results as they are. Do
not commit data, credentials or run outputs. Frozen experiment files (`configs/`, `docs/*_PROTOCOL.md`)
are never edited after their results are known: create a new experiment ID.

A change breaks compatibility if it removes a public name, changes a default or an axis, or makes an
exported file unreadable. Say so under "Changed" in the changelog.
