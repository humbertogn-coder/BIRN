# Decision log

Each entry records a choice that fixes or deviates from `docs/PROJECT_MASTER.md`.
Format: ID, date, status, decision, rationale, consequences. Newest entries at the bottom.

---

## D-0001 — Development workspace and delivery (2026-12-08, active)

**Decision.** Phase 0 and Phase 1 were developed in an isolated Linux cloud workspace
(`/home/claude/BIRN`, Python 3.13, 2 CPU cores, no GPU) because no local folder was
connected to the session and no GitHub account was linked. The repository is delivered to
the project lead as a Git bundle (full history) plus a source archive. No remote is
configured.

**Rationale.** The master spec allows local or cloud execution; nothing was pushed or
published.

**Consequences.** Carlos creates the private `BIRN` GitHub repository and pushes from
Anaconda Prompt, or connects a local folder / GitHub so the agent can do it with explicit
authorization.

## D-0002 — Commit identity (2026-12-08, active)

**Decision.** Commits created by the AI agent use the agent identity
`Claude <noreply@anthropic.com>` with an AI co-author trailer. No commits under Carlos's or
Prof. Balbuena's identity were made.

**Rationale.** Transparent attribution of AI-assisted changes (master spec §9.3).

**Consequences.** Carlos may keep this history or squash/re-commit under his own identity
before the first push. AI assistance is not authorship.

## D-0003 — Python >= 3.12 instead of 3.11 (2026-12-08, active; deviation from §9.1)

**Decision.** `requires-python = ">=3.12"`; `environment.yml` uses `python=3.12`.

**Rationale.** Verified on 2026-12-08: `jax`/`jaxlib` 0.12.1 declare
`Requires-Python >=3.12`; `pip download` finds no `jaxlib==0.12.1` wheel for Python 3.11 on
`win_amd64`, but finds `jaxlib-0.12.1-cp312-cp312-win_amd64.whl`. Pinning Python 3.11 would
force an older JAX/Diffrax stack.

**Consequences.** The conda command in master §9.1 becomes `conda create -n birn python=3.12`.
Native Windows CPU installation must still be confirmed on Carlos's machine.

## D-0004 — Dependency bounds and verified versions (2026-12-08, active)

**Decision.** `pyproject.toml` brackets the versions actually tested
(`jax>=0.12,<0.13`, `diffrax>=0.7.2,<0.8`, `optax>=0.2.9,<0.3`, `numpy>=2,<3`,
`scipy>=1.13,<2`). `requirements-verified.txt` records the exact environment where the test
suite passed.

**Rationale.** Master §8 forbids unbounded dependencies; JAX makes breaking changes between
minor versions.

## D-0005 — Packaging (2026-12-08, active)

**Decision.** `src/` layout, `hatchling` build backend, classifier
`Private :: Do Not Upload` (PyPI rejects uploads carrying it).

**Rationale.** Standard, editable installs on Windows and Linux; protects against an
accidental public release before approval. Import name `birn`; PyPI name availability not
checked (no web access in this session).

## D-0006 — Continuous integration scope (2026-12-08, active)

**Decision.** GitHub Actions runs ruff + pytest on CPU for Ubuntu (py3.12, py3.13) and a
Windows py3.12 smoke job. No training or benchmarks in CI.

**Consequences.** The workflow has not run yet (no remote). First push will exercise it.

## D-0007 — Literature verification deferred (2026-12-08, open)

**Decision.** `docs/LITERATURE.md` lists the 14 starting references exactly as given in the
master spec, marked **unverified**.

**Rationale.** Web search and web fetch were not available in this session, so DOIs,
metadata and code repositories could not be checked or read. Nothing was added from memory.

**Consequences.** Literature verification and the prior-art search remain open Phase 0 items.

## D-0008 — No license or citation metadata yet (2026-12-08, active)

**Decision.** No `LICENSE` or `CITATION.cff`; `pyproject.toml` declares no license.

**Rationale.** Master §8/§9.3: license, IP (TAMU/TEES), authorship and release require the
researchers' approval.
