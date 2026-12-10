# BIRN-Plant protocol

_Created 2026-12-10 (Phase 0 of the plant extension). Specification:
`docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md`. General rules:
`docs/BENCHMARK_PROTOCOL.md` (an experiment is a committed configuration and script before
any test-set evaluation; a change after seeing test results is a new experiment)._

**Status.** Phase 0 (audit) and Phase 1 (exact primitives) are done. No learning experiment
of the plant extension has been run. Sections 1–4 are fixed and implemented. Section 5 is a
**proposal that needs Carlos's approval** before any Phase 2 run.

## 1. Conventions (fixed, implemented, tested)

| Item | Convention |
|---|---|
| Time | Regular grid, unit interval. Input `u[j]` is held constant over `[t_j, t_j + dt)`; feature `j` is the state at the end of that interval and may depend on `u[0..j]` only. Identical to `birn.network.SequenceReactorModel` and to all earlier sequence benchmarks. |
| Targets | Causal: `y[j]` is computable from `u[0..j]` (`birn.tasks`). |
| Semantics | `signal` units act on dimensionless features; `physical` units book-keep flows and molar fluxes. They are separate functions and are never mixed implicitly. |
| Delay | In sampling intervals; interpolated tap `z[j] = (1 − α) u[j − d] + α u[j − d − 1]`; history before the first sample is a documented fill value (default 0) and a validity mask is returned. |
| Precision | float64 for all verification and benchmarks. |
| Metric | `birn.metrics.nrmse`: RMSE divided by the standard deviation of the true values on the evaluation set (1.0 = mean predictor). Raw RMSE reported as well. |
| Readout | `birn.readout.ridge_fit` on standardized features, fitted on training rows only, penalty chosen on validation only. |

Not supported in Phase 1 (rejected or absent, not approximated silently): irregular grids for
the delay and the cascade (the tank bank accepts per-step intervals), instantaneous recycle
loops, physical-mode pure delay with inventory, variable-volume tanks.

## 2. Accounting (fixed)

Every model is reported with three separate counts; none is hidden inside another:

1. trainable parameters, encoder and readout included, with linear (readout) and nonlinear
   parameters listed separately;
2. latent dynamic states;
3. stored-history samples: a delay buffer holds `max_delay + 2` samples per channel
   regardless of the number of taps.

Timing is reported as first call (compilation included) and steady-state execution
separately, on the same hardware, sequence length and batch size.

## 3. Numerical gates (declared before the first test run)

Declared in `tests/tolerances.py` on 2026-12-10, before the first run of the plant tests.

| Gate | Tolerance | Measured in Phase 1 |
|---|---|---|
| Exact transitions vs closed form (float64) | atol 1e-9, rtol 1e-7 | all pass |
| Algebraic routing balances | atol 1e-12 | all pass |
| Exact transition vs tight adaptive solve (rtol 1e-10, atol 1e-12) | atol 1e-8 | all pass; 3.2e-11 on the 32-tank line of the example |
| Autodiff vs central differences / analytic | rtol 1e-6, atol 1e-9 (existing project values, stricter than the 1e-5 proposed in the specification) | all pass |
| Causality | bitwise identity of past features when future inputs change | all pass |
| Regression | full existing suite | see `docs/STATUS.md` |

Two tests were wrong on their first run and were corrected without touching a declared
tolerance (`docs/DECISIONS.md` D-0036).

## 4. Audit findings that constrain later phases

1. **The earlier tubular experiment is complete, not ongoing.** `phase5a-trainable-pfr-v1`
   trained a residence time *per tank* (and feed gain and bias) with variable projection and
   lost clearly to GRU-16. The specification recommends training the total residence time
   first; that simpler variant has not been run.
2. **The two "CSTR chains" of the screening differ by design**, which explains their gap on
   delay-3 (0.007 vs 0.32): the tubular line is inert and fed only at the inlet, so the input
   is convected through 32 stages; the "CSTR chain" is the Phase 3 design, 8 tanks with the
   4-species memory motif, **every tank fed with the input**, coupled by a directed flow. The
   second is a bank of low-pass filters with weak coupling, not a delay line.
3. **In signal mode the linear primitives are known models under another name.** The pure
   delay with a linear readout is the tapped delay line that already serves as a reference
   (delay tasks: error 0; NARMA-10: 0.395). The tank bank is a diagonal linear state-space
   model. Tanks in series are the gamma memory. Against those controls a *linear* plant can
   only tie, by construction. A difference can only come from optimisation, conditioning,
   constraints, or the nonlinear units.
4. **Conditioning.** The standardized features of a 32-tank line (total time 12) have a
   condition number of about 1e16 on the example input: they are numerically rank deficient.
   With a small ridge penalty the readout amplifies solver error: the gradient of the
   variable-projection objective differed by 1.9e-3 (relative) between the training solver
   and the exact update, and by 6.5e-9 between a tight solve and the exact update. Feature
   rank and readout penalty must be reported in every experiment.
5. **Test sequences of the earlier benchmarks are no longer untouched.** The NARMA-10 test
   sequence (data seed 403) has been evaluated in six experiments and the delay test
   sequences (data seed 303) in three, and those results informed this design. Plant experiments use new data seeds (§5.2); the old sequences may
   be reported only as a labelled legacy comparison.

## 5. Proposal for Phase 2 and the primary outcome (needs approval)

### 5.1 What Phase 2 can and cannot show

Because of finding 3, Phase 2 ("trainable memory") is a calibration phase: recall curves by
lag, effect of learning time constants and total residence time, feature rank, runtime
against a GRU. Ties with the gamma memory and the diagonal state-space model are the
expected outcome and are not evidence for or against the extension. The decisive comparison
is Phase 3 (nonlinear reaction units against explicit lag products, delay + MLP and GRU).

### 5.2 Proposed frozen elements

| Element | Proposal |
|---|---|
| Tasks | Delay recall at lags 1, 3, 5, 10, 20, 30 and NARMA-10 from `birn.tasks` (unchanged generators); delayed product `y[j] = u[j] u[j − d]` with `u ~ U[0, 1]`, to be added to `birn.tasks` with its own tests before use. |
| Lengths | 4000 / 1000 / 2000 steps (train / validation / test), evaluation washout 100, as before. |
| Data seeds | New: train 1301, validation 1302, test 1303 (delay family); 1401–1403 (NARMA-10); 1501–1503 (delayed product). |
| Model seeds | Pilot: 0, 1, 2. Confirmatory: 10–14 (five, not used in the pilot). |
| State budgets | 4, 8, 16, 32 latent states; buffer size reported separately. |
| Controls (Tier 0) | Mean, linear regression on lags, tapped delay line with the same stored history, lag-product regression, delay + MLP, diagonal linear state-space model, discrete gamma memory, echo state network, original BIRN, GRU, MLP. |
| Training | Readout-only, joint Adam and variable projection reported as distinct settings; the same options offered to every model with a linear readout. |
| Budget | Pilot at most 2 CPU-hours in total, failed runs included. |

### 5.3 Proposed primary outcome and decision rule

- **Primary task family:** nonlinear temporal interaction (delayed product and NARMA-10),
  evaluated in Phase 3 on the confirmatory seeds.
- **Rule:** the extension is supported only if the hybrid plant model reduces test NRMSE by at
  least 10 % relative to the strongest matched non-oracle control, consistently over the five
  confirmatory seeds; or reaches comparable error with a measured, materially lower compute
  or data cost. Otherwise the broad claim is dropped and the result is reported as negative.
- **Prior expectation, stated before running:** on NARMA-10 the strongest control is GRU-16
  (0.036 on the legacy sequence) and no reactor model has come within a factor of ten of it.
  A win under this rule is unlikely; the more plausible useful outcomes are a quantified
  speed-up from exact updates and a clear map of where each memory kernel fails.

## 6. Reproduction

```text
python -m pytest -q tests/test_plant_units.py tests/test_plant_delay.py tests/test_plant_cascade.py tests/test_plant_gradients.py tests/test_plant_causality.py
python examples/plant_memory.py
```
