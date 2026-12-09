# Benchmark protocol

Each experiment is defined by a committed configuration file and script **before** any
test-set evaluation. Changing a definition after seeing test results creates a new
experiment ID; the old results stay in the record (master spec §1.3, §7.3).

## phase2-pilot-v1 (frozen 2026-12-08)

Config: `configs/phase2_pilot.json`. Script: `benchmarks/synthetic/phase2_pilot.py`.

**Question.** Can a fixed-topology BIRN (4 compartments × 4 species, memory motif) learn a
static nonlinear map and a temporal task better than trivial baselines (H1, Phase 2 gate)?
How does it compare, at this pilot scale, with its linear-motif ablation and with standard
neural baselines?

### Tasks (generators in `birn.tasks`, independent of model code)

| Task | Inputs | Target | Split sizes | Primary metric |
|---|---|---|---|---|
| `xor` | `x ~ U[0,1]²` | 1 iff exactly one coordinate > 0.5 | 512 / 256 / 2048 | accuracy |
| `friedman1` | 10 features `U[0,1]` (scikit-learn generator, noise 1.0) | Friedman #1 | 512 / 256 / 2048 | R² (also RMSE) |
| `delay` | `u ~ U[0,1]` i.i.d. | `u[n−3]` | 4000 / 1000 / 2000 steps | NRMSE |
| `narma10` | `u ~ U[0,0.5]` | NARMA-10 `s[n+1]` | 4000 / 1000 / 2000 steps | NRMSE |

All inputs are nonnegative, so no signed-split encoding is used: any nonlinearity in the
reactor models comes from the kinetics, not from the encoding. Splits use different data
seeds. Regression/sequence targets are standardized with training statistics only.
Sequence metrics exclude the first 100 test steps (washout).

### Models

| Model | Description |
|---|---|
| `birn` | memory motif; static: closed ring with passive membranes, horizon 5; sequence: directed chain of 4 CSTRs, input sets the feed of `A`, interval 1 |
| `birn_linear` | identical, linear-only motif (ablation; same parameter count) |
| `mlp` | tanh MLP, 1 hidden layer of 16 (static) |
| `gru4`, `gru16` | GRU with 4 (≈ parameter-matched) or 16 hidden units + linear readout (sequence) |
| references | majority class, logistic regression, mean, ridge (static); mean, ridge on 10 input lags, input persistence (delay), previous target (uses past labels — extra information, not a fair competitor) |

### Training and selection (identical for all gradient-trained models)

AdamW, gradient clipping at global norm 1.0, no weight decay. Static: 1500 steps, batch 128.
Sequence: 1200 steps, batch 8 windows of 80 steps (loss after a 30-step window washout),
windows with stride 10 from the training sequence. Learning rate chosen from
{0.01, 0.03, 0.1} by the best validation value of seed 0; seeds 1 and 2 reuse it. The
parameters with the best validation value are evaluated once on the test split. BIRN is
trained with adaptive Tsit5 (rtol 1e-6) and re-evaluated with rtol 1e-9 as a solver check.

### Gate (Phase 2)

Pass if `birn` beats the trivial baseline on the test set (mean over seeds) on at least one
static task (accuracy > majority; R² > 0) **and** at least one temporal task (NRMSE below
the mean predictor). Comparisons with MLP/GRU are reported but are not part of the gate.

### Known limitations of this pilot

Three seeds, one topology per setting, a small learning-rate grid, short training budgets
(chosen from validation-only calibration runs for wall-time reasons), and float64 on 2 CPU
cores. Results are indicative, not a ranking of methods.

## phase3-comparison-v1 (frozen 2026-12-08)

Config: `configs/phase3_comparison.json`. Script: `benchmarks/synthetic/phase3_comparison.py`
(imports data preparation and reference baselines unchanged from the Phase 2 script).

**Questions.** (1) H2 — does the compartmental structure help compared with an unstructured
monolithic reaction network of equal size, with disconnected compartments, and with a single
compartment? (2) Was Phase 2 limited by concentration scale (near-linear kinetics), by size,
or by the optimization budget? (3) How do trained kinetics compare with fixed random kinetics
(reservoir) and with a generic Neural ODE of equal state dimension?

**Tasks.** Friedman #1 (static) and NARMA-10 (temporal), with the Phase 2 splits, seeds,
standardization and metrics (R², NRMSE).

**Trained variants** (identical training budget to Phase 2; learning rate from {0.03, 0.1}
on seed 0; seeds 0–2):

| Variant | States | Description |
|---|---|---|
| `birn_n4` | 16 | Phase 2 BIRN (static: ring of membranes; sequence: directed chain of CSTRs) |
| `mono16` | 16 | one compartment, 16 species, random mass-conserving network: conversion ring + random conversions + 4 catalytic steps; total reactions = BIRN kinetic parameters (static 40, sequence 36); inputs into 4 species; structure seed 0 |
| `birn_n4_disconnected` | 16 | 4 compartments, no transport (sequence: parallel CSTRs) |
| `birn_n1` | 4 | single compartment |
| `birn_n8` | 32 | 8 compartments, default topology |
| `birn_n4_scale4` | 16 | `birn_n4` with 4× initial input concentrations (encoder range and bias) |
| `node16` | 16 | Neural ODE, tanh MLP vector field (width 16), same solver policy |
| `mlp`, `gru4`, `gru16` | — | Phase 2 neural baselines at the same budget |

**Long-budget check.** `birn_n4` retrained with 2× steps at its selected learning rate.

**Reservoir screening.** Kinetics, transport, flows and encoder fixed at their random
initialization; only a ridge readout on standardized concentrations is fitted (α from
{1e-8 … 1} on validation). Configurations: N = 1, 4, 8, 16, 32; N = 8 with no / chain /
ring / complete transport; homogeneous (k = 1) and wide (0.01–100) rate ranges; 4× input
scale; linear-only motif. Seeds 0–2.

**Pre-declared readings** (descriptive, n = 3, no significance claims): a variant is
"clearly better" if the difference of means exceeds the sum of the two seed SDs. Phase 3
gate (master spec §10): the matched-budget comparison is reported with errors, costs and
seed variability, and where compartmentalization helps or fails is explained.

**Theory used in the interpretation.** For equal volumes a compartment network is exactly a
monolithic network over species copies (transport = first-order interconversion);
verified numerically in `tests/test_phase3.py` (`birn.equivalence.to_monolithic`).

## phase3b-quickfix-v1 (frozen 2026-12-09)

Config: `configs/phase3b_quickfix.json`. Script: `benchmarks/synthetic/phase3b_quickfix.py`.

**Question.** Do the two bottlenecks identified in Phase 3 explain BIRN's weakness?
(1) *Training*: variable projection — at every step the readout is the closed-form ridge
solution on the batch features (`birn.readout.ridge_fit`, α = 1e-4·n on standardized
features) and the gradient updates only kinetics, transport, flows and encoder; the final
readout uses the Phase 3 reservoir procedure (standardize, ridge, α from {1e-8 … 1} on
validation). (2) *Inputs*: inputs feed all four species of every compartment (16 channels
for N = 4) instead of `A` only.

**Variants** (Friedman #1 and NARMA-10, same data, budgets, learning-rate protocol and seeds
as Phase 3): `n4_adam_allinputs` (input fix only), `n4_varpro` (training fix only),
`n4_varpro_allinputs` (both), `n4disc_varpro_allinputs` (both, disconnected compartments),
`n8_varpro_allinputs` (both, N = 8); reservoirs with all-species inputs for N = 4, 8, 32.
Comparison rows are the Phase 3 results (deterministic; reproduced exactly in Phase 3).

**Calibration disclosure.** Before freezing, two 200–300-step validation-only runs checked
that variable projection trains (Friedman validation MSE 0.57 → 0.06–0.09; NARMA-10
validation NRMSE 0.62 → 0.52). No test data were used.

**Readings** (heuristic as in Phase 3): training fix = `n4_varpro` vs Phase 3 `birn_n4`;
input fix = `n4_adam_allinputs` vs `birn_n4` and `n4_varpro_allinputs` vs `n4_varpro`;
every variant vs Neural ODE, MLP (static), GRU-4 and GRU-16 (sequence).

## phase3c-fair-v1 (frozen 2026-12-09)

Config: `configs/phase3c_fair.json`. Script: `benchmarks/synthetic/phase3c_fair.py`.

**Question.** Under *identical* training and readout procedures, how does BIRN compare with
MLP, GRU and Neural ODE baselines? (Phase 3b gave only BIRN the closed-form readout.)

**Procedure for every model.** Variable projection: features are BIRN concentrations, the
MLP hidden layer (tanh, 16), GRU hidden states (4 or 16) or Neural ODE states (16); the
readout is re-solved in closed form at every step (`birn.readout.ridge_fit`, λ = 1e-4,
penalty λ·n on standardized features) and Adam updates only the feature-generating
parameters. Final readout: same function, λ from {1e-5, 1e-4, 1e-3, 1e-2} chosen on
validation (minimum penalty fixed, D-0029), fitted on the full training split, test
evaluated once. Learning rate from {0.01, 0.03, 0.1} on seed 0 for every model; seeds 0–2;
Phase 3 budgets and data. Parameter counts include the readout for all models.

**Models.** Friedman #1: `birn_n4` (A inputs), `birn_n8_allinputs`, `mlp16`, `node16`.
NARMA-10: `birn_n4`, `birn_n8_allinputs`, `gru4`, `gru16`, `node16`.

**Reading.** For each BIRN variant and each baseline: clearly better / clearly worse / not
distinguishable (difference of means vs sum of seed SDs, n = 3; descriptive only).

## phase4b-sakuu-forecast-v1 (frozen 2026-12-09) — first real-data benchmark

Config: `configs/phase4b_sakuu_forecast.json`. Script:
`benchmarks/batteries/phase4b_sakuu_forecast.py`. Data: `data/processed/sakuu_cycles.csv`
built by `benchmarks/batteries/sakuu_audit.py` (not in Git; see `docs/DATA_AUDIT_SAKUU.md`).

**Question.** From the first K regular cycles of a held-out lithium-metal cell, how well can
its capacity-retention trajectory and its smoothed coulombic inefficiency be forecast, and
does a mechanism-structured BIRN-Physics model help compared with simple and neural
baselines, within a design (leave-one-cell-out) and for an unseen design
(leave-one-group-out)?

**Targets** (both causal): retention = 100 × trailing 9-cycle median of `Q_d / Q_ref`
(`Q_ref` = median of regular cycles 1–5); inefficiency = 100 × (1 − ΣQ_d/ΣQ_c) over the
trailing 20 regular cycles (signed, never clipped). Formation cycle excluded.

**Task.** K ∈ {50, 100}; forecast cycles K+1 … min(last cycle, 450). All 23 cells have at
least 328 regular cycles, so no cell is dropped (no attrition). Metric: per-cell RMSE,
macro-averaged; early (≤ 250) and late (> 250) segments reported.

**Models and information.** All models see the same observed window and the nominal charge
rate. Baselines: persistence, linear extrapolation, training-mean curve, ridge on five
early-cycle features, autoregressive GRU (hidden 8, two seeds, inner validation on 4
training cells). BIRN-Physics: `birn.physics.FullCellFadeModel`, global kinetics trained on
the training cells' retention, per-cell latent effects fitted on the observed window only;
inefficiency derived. Hyperparameters fixed a priori; no tuning on held-out cells.

**Leakage controls.** Group- or cell-disjoint folds; scalers and curves from training cells
only; causal smoothing; latent effects and offsets from cycles ≤ K (unit tests in
`tests/test_sakuu_protocol.py`).

**Statistics and verdict.** Cell-level bootstrap (5000 resamples) for the macro RMSE and for
the paired difference BIRN-Physics − best baseline; "better"/"worse" only if the 95 % interval
excludes zero. Leave-one-group-out has only four designs; cells within a group are
near-replicates, so intervals understate design-level uncertainty.

## phase5a-trainable-pfr-v1 (frozen 2026-12-09)

Config: `configs/phase5a_trainable_pfr.json`. Script:
`benchmarks/synthetic/phase5a_trainable_pfr.py`. Motivated by the exploratory screening
`explore-reactor-zoo-v1` (`docs/EXPLORATION.md`), in which an inert tanks-in-series reactor
was the best fixed chemical reservoir.

**Question.** Does training the residence times (and, for a second design, side-stream taps
and a bimolecular mixing step) of a tubular reactor network improve on the fixed random
line, and how does it compare with GRUs trained by the same procedure?

**Models** (variable projection, Phase 3c readout procedure, learning rate from
{0.01, 0.03, 0.1} on seed 0, seeds 0–2, 1200 steps): `pfr_line` — 32 inert tanks in series,
trainable residence time per tank (floor 0.05), feed gain and bias; `pfr_mixer` — 14-tank line
plus 6 mixer CSTRs fed with fresh A and a delayed side stream B taken from a trainable
softmax mixture of line tanks, `A + B → P`; `gru4`, `gru16`, `gru32`. Not trained, for
reference: ridge on the last 32 inputs; the fixed `pfr_inert` and ESN-32 of the screening.

**Tasks.** Delay-10 and NARMA-10 (Phase 2 generators and data seeds; test NRMSE after a
100-step washout). **Reading:** each tubular model vs each GRU (difference of means vs sum
of seed SDs, n = 3); trained vs fixed line. `pfr_line` is linear in the input, so on
NARMA-10 it cannot beat the linear reference by construction; it is included to measure
what training the delays alone buys.
