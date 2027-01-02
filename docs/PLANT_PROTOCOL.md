# BIRN-Plant protocol

_Created 2026-12-10 (Phase 0 of the plant extension). Specification:
`docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md`. General rules:
`docs/BENCHMARK_PROTOCOL.md` (an experiment is a committed configuration and script before
any test-set evaluation; a change after seeing test results is a new experiment)._

**Status.** Phase 0 (audit) and Phase 1 (exact primitives) are done. Carlos approved the
proposal of §5 on 2026-12-10. Phases 2 and 3 are specified in §6 and §7; both configurations
were committed together (`26b0508`), before any test-set evaluation of either, and have
been run; results are in `docs/PLANT_RESULTS.md`.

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
   sequences (data seed 303) in three, and those results informed this design. Plant
   experiments use new data seeds (§5.2); the old sequences may
   be reported only as a labelled legacy comparison.

## 5. Proposal for Phase 2 and the primary outcome (approved by Carlos, 2026-12-10)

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

## 6. `plant-phase2-memory-v1` (frozen 2026-12-10) — calibration of memory operators

Config: `configs/plant/phase2_memory.json`. Script: `benchmarks/plant/run.py`.

**Question.** At a fixed number of features read out linearly (K = 4, 8, 16, 32), how do the
linear plant units compare with the models they coincide with or resemble, and does learning
delays and time constants help? Not a test of the extension (§5.1).

| Task | Definition | Data seeds (train / val / test) | Metric |
|---|---|---|---|
| `recall` | `u ~ U[0,1]`; six outputs `u[n − d]`, d = 1, 3, 5, 10, 20, 30, from one feature set | 1301 / 1302 / 1303 | mean test NRMSE over the six lags; per-lag values and summed squared correlation also reported |
| `narma10` | `birn.tasks.narma10` | 1401 / 1402 / 1403 | test NRMSE |

Lengths 4000 / 1000 / 2000, evaluation washout 100. Fifteen model templates × four budgets
(see the config for each definition): tapped delay line; delay taps (fixed evenly spread,
learned); tank bank (log-spaced, random, learned); diagonal and dense linear state-space
models; tanks in series (fixed, total time learned, every stage learned); discrete gamma
memory (fixed μ = 0.5, learned); echo state network; GRU.

**Training.** Identical for every trainable model and identical to `phase5a`: variable
projection (ridge penalty 1e-4 in the loop), AdamW, 1200 steps, batches of 8 windows of 80
steps (30-step window washout), gradient clipping at 1.0; learning rate from
{0.01, 0.03, 0.1} by the validation value of seed 0; seeds 0–2. Fixed models: readout only.
Final readout penalty from {1e-5 … 1e-2} on validation; test split evaluated once.

**Deviations from the proposal in §5.2, decided before any evaluation.** (1) The six lags are
one multi-output task rather than six tasks, so that a model cannot spend all its features
on a single lag. (2) Joint Adam training of the readout is not run (phase3b/3c already
showed it is clearly worse for every model). (3) The original BIRN is compared in Phase 3
only. (4) The delayed-product task belongs to Phase 3.

**Readings (descriptive).** Listed in the config; differences are called clear when the
difference of means exceeds the sum of the seed standard deviations (n = 3).

**Budget.** 3600 s of wall time on 2 cores (2 CPU-hours), failed runs included; the runner
stops when it is exceeded.

## 7. `plant-phase3-hybrid-v1` (frozen 2026-12-10) — primary outcome

Config: `configs/plant/phase3_hybrid.json`. Same script.

**Question (H2).** Does a plant model with reaction units learn nonlinear temporal
interactions better than explicit lag products, delay + MLP and recurrent networks?

| Task | Definition | Data seeds | Metric |
|---|---|---|---|
| `delayed_product` | `u ~ U[0,1]`; `y[n] = u[n] u[n − 5]` | 1501 / 1502 / 1503 | test NRMSE |
| `narma10` | as above (same sequences as Phase 2; frozen in the same commit) | 1401 / 1402 / 1403 | test NRMSE |

| Model | Role | Description |
|---|---|---|
| `plant_hybrid` | **candidate** | 12 learned delay taps + 12 learned tanks + 8 reaction units (`A + B ⇌ P` in a mixed tank fed with two delayed copies of the input; learned delays, time constant, `k_f`, `k_r`; feature = `P`); 32 features; reaction units integrated with the adaptive training solver, re-checked with a tight solver |
| `plant_weak` | ablation | same units in their closed-form weak-reaction limit (no depletion, no reverse reaction) |
| `plant_product` | control | units replaced by the explicit product of the two taps passed through an exact tank |
| `plant_linear` | control | no interaction units: 12 delay taps + 12 tanks + 8 tanks in series |
| `lag_product11` | control | ridge regression on the last 11 inputs and all their pairwise products (77 features) |
| `delay_mlp` | control | last 12 inputs → tanh layer of 32 → linear readout |
| `gru16`, `gru32` | control | GRU, variable projection |
| `esn32` | control | fixed random reservoir |
| `tapped_delay32` | control | last 32 inputs, linear |
| `birn_n4` | control | original BIRN of `phase3c-fair-v1` (4 compartments × 4 species); learning rate fixed a priori to the value selected there (0.1) to save compute |

Training as in §6; learning rate selected with model seed 0; **five confirmatory seeds
10–14**, none used for selection.

**Decision rule (primary outcome, fixed before running).** Per task, the strongest control is
the control with the lowest mean test NRMSE. The extension is supported on a task if
(a) the candidate's mean test NRMSE is at least 10 % below it **and** the candidate is better
in each of the five paired seeds, or (b) the candidate is within 10 % of it and its mean
training wall time is at most half of that control's. It is supported overall only if it is
supported on both tasks. Otherwise the broad claim is dropped and the result is reported as
negative. `plant_weak` is reported as an ablation and is not a control.

**Prior expectation (written before running).** `lag_product11` contains the exact target of
the delayed-product task among its features; GRU-16/32 reached 0.036/0.023 on the legacy
NARMA-10 sequence. Support under this rule is unlikely.

**Budget.** 6300 s of wall time on 2 cores (3.5 CPU-hours), failed runs included. Together
with Phase 2 this stays below the 8 CPU-hour limit that the specification sets for an
extended pilot.

**What was seen before freezing.** Calibration runs on separate data seeds (9301–9503), one
learning rate (0.03), model seed 0, **validation split only**: no crash, no non-finite value;
training time per run 4–10 s for the closed-form models and GRUs, 110–127 s for
`plant_hybrid`. The validation errors of those runs were printed and therefore seen
(`docs/DECISIONS.md` D-0037 lists them). No model, task, hyperparameter or rule was changed
after seeing them.

## 8. Reproduction

```text
python -m pytest -q tests/test_plant_units.py tests/test_plant_delay.py tests/test_plant_cascade.py tests/test_plant_gradients.py tests/test_plant_causality.py
python examples/plant_memory.py
python benchmarks/plant/run.py --config configs/plant/phase2_memory.json --part run --resume
python benchmarks/plant/run.py --config configs/plant/phase2_memory.json --part summary
python benchmarks/plant/run.py --config configs/plant/phase3_hybrid.json --part run --resume
python benchmarks/plant/run.py --config configs/plant/phase3_hybrid.json --part summary
```
