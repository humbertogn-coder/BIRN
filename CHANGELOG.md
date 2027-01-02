# Changelog

## 0.1.0rc2 — 2027-01-01 (local candidate, not published)

### Added

- `lab.Training`: `lab.fit` and `lab.Case` can adjust the `trainable` parameters of signal graphs, alone or
  together with the readout. Every value comes with an interval, or with a statement that the data do
  not fix it. Local optima, failed starts and values at a bound are announced.
- Lesson 7: what a steady input can and cannot say about a residence time.
- Lesson 8 with the frozen protocols `library-trained-v1` and `library-trained-v2`.
- `benchmarks/library/interval_coverage.py`.

### Changed

- A note about `seed` now says that the fit is deterministic. Comparison rows have two more fields,
  `graph_parameters_fitted` and `estimates`. `fitted_parameters` includes trained graph parameters.

### Verified

- Windows with Python 3.12: library tests of 0.1.0rc1 and lessons 1–7.

## 0.1.0rc1 — 2027-01-01 (local candidate, not published)

### Added

- `birn.lab`: editable signal and physical graphs with one validator, JSON files, descriptions and
  Mermaid drawings; `run`, `run_batch` and protected exports with provenance.
- Ridge readouts for several targets with masks, selectors and validation-chosen penalty; exact,
  mean and delayed-input controls; comparisons that keep failed rows; models that can be reloaded.
- Data set `pulse_memory` and frozen protocol `library-pulse-v1`.
- Lessons 1–6 in `examples/library/` and `scripts/library_smoke.py`.
- User documentation, integration map and evidence table.

### Changed

- Version from `0.0.1.dev0` to `0.1.0rc1`. The former README is now `docs/RESEARCH_INDEX.md`.
- Source archives contain the library files only, not the internal research documents.

### Unchanged

- All public names of `birn`, `birn.plant` and the other numerical modules, and every frozen research
  protocol.
