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
