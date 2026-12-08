# BIRN — Bio-Inspired Reactor Networks

Differentiable compartmental chemical reaction networks for scientific machine learning and
dynamical systems. **Private research prototype (pre-alpha).** Nothing here demonstrates
that the method works; see `docs/STATUS.md` for what has actually been implemented and
measured.

## Status

Phase 0 (project setup). No numerical functionality is implemented yet.

## Install (CPU)

Windows, Anaconda Prompt, from the repository root:

```bat
conda env create -f environment.yml
conda activate birn
python -m pip install -e ".[dev]"
python -m pytest -q
```

Python >= 3.12 is required (JAX 0.12). See `docs/DECISIONS.md` D-0003.

## Documentation

- `docs/PROJECT_MASTER.md` — scientific and engineering specification (internal)
- `docs/STATUS.md` — current state, measured results, open risks
- `docs/ROADMAP.md` — phases and acceptance gates
- `docs/DECISIONS.md` — decision log
- `docs/LITERATURE.md` — prior-art matrix (unverified skeleton)
- `AGENTS.md` — instructions for AI coding agents

## Licence and citation

Not yet decided. All rights reserved until the researchers approve a licence.
