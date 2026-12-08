# AGENTS.md — instructions for AI coding agents working on BIRN

Read `docs/PROJECT_MASTER.md` completely before changing anything. It is the scientific
specification; this file is the short operational summary. Then read `docs/STATUS.md`
(where the project stands) and `docs/DECISIONS.md` (why things are the way they are).

## Communication

- Talk to the project lead (Carlos) in **Spanish**; explain computer-science concepts in
  chemical-engineering terms.
- Everything in the repository is **English**: code, comments, docstrings, docs, plots,
  commit messages.
- Report actual results only. Never fabricate numbers, citations, tests, commits, remote
  operations or hardware. Record negative results and failed runs in `docs/STATUS.md`.

## Boundaries

- Modify only this repository. Never touch unrelated folders, global configuration,
  credentials or other repositories.
- Ask before irreversible actions, pushes, external data transfers, spending money,
  changes of scientific scope, or anything public. Never force-push or reset human work.
- No private/unpublished TAMU data, kMC outputs or credentials in Git or external services.
- Do not add `LICENSE`, `CITATION.cff`, authors, ORCIDs or affiliations without approval.
  Do not imply endorsement by Prof. Perla B. Balbuena.

## Working loop

1. Inspect workspace, `git status`, environment. Report what exists.
2. Small, testable increments. Run `python -m pytest -q` and `python -m ruff check .`
   before every commit.
3. Update `docs/STATUS.md` (results, failures, next steps) and `docs/DECISIONS.md`
   (any deviation from the master spec, with date and rationale).
4. Do not change benchmark definitions after seeing held-out results without logging a new
   experiment.

## Engineering conventions

- Python >= 3.12, JAX + Diffrax + Optax. Do not reimplement autodiff or ODE libraries.
- Pure functional numerical core: static structure in frozen dataclasses, trainable or
  physical parameters in pytrees (`NamedTuple`), explicit PRNG keys.
- The ODE state is **amounts** `n` with shape `(n_compartments, n_species)`; concentrations
  are `n / V`. Physical parameters passed to the core are already constrained (positive);
  raw-to-physical transforms (`softplus`) live outside the vector field.
- Float64 for reference/validation runs (`jax.config.update("jax_enable_x64", True)`); the
  library never flips that flag on import.
- No silent clipping of concentrations; report minimum states and solver failures.
- Tests use predeclared tolerances (master spec §11). Changing a tolerance requires a
  numerical justification in `docs/DECISIONS.md`.
- Every figure or table comes from stored run artifacts with a manifest (Git SHA, versions,
  config, seeds, hardware, timestamps).

## Commands

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python examples/phase1_reference_checks.py   # writes artifacts/phase1/
```

## Map

- `src/birn/stoichiometry.py` — reaction networks, stoichiometric matrix, conservation laws
- `src/birn/kinetics.py` — mass-action rates, positive parameterizations
- `src/birn/transport.py` — passive and directed inter-compartment fluxes
- `src/birn/topology.py` — edge-list builders (none, chain, ring, star, complete)
- `src/birn/reactors.py` — compartment network balances, simulation, diagnostics
- `src/birn/solvers.py` — fixed-step RK4 and Diffrax adaptive solvers
- `src/birn/motifs.py` — reference reaction motifs (incl. the four-species memory motif)
- `src/birn/provenance.py` — run metadata for manifests
- `tests/tolerances.py` — predeclared numerical tolerances
- `docs/MATHEMATICS.md` — the equations actually implemented, with sign conventions
