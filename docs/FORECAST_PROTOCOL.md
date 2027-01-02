# forecast-v1 — protocol (forecasting battery ageing with hybrid and exotic architectures)

_Frozen 2026-12-16 after tuning on validation and before any test forecast was computed.
Configuration `configs/forecast/forecast_v1.json`; frozen model configurations
`configs/forecast/forecast_v1_selection.json`; code `src/birn/forecast/`,
`benchmarks/forecast/`; tests `tests/test_forecast.py`. Decision record D-0047._

## 1. Question

Carlos (2026-12-15): using the PyBaMM synthetic data, use hybrid architectures (and exotic
ones) to *predict* ageing better. BIRN reactor layers are excluded because they did not
help. In plain words: **given the first 50 cycles of a new cell and its planned future
protocol, can hybrid physics–machine-learning models forecast its capacity over the next
200 cycles better than physics alone or machine learning alone?**

## 2. Data: a PyBaMM fleet (`birn.forecast.truth`)

One chemistry: PyBaMM 26.12 DFN with OKane2022 (LG M50, 5 Ah), with every degradation
mechanism active at once. That means solvent-diffusion-limited SEI (with porosity change),
lithium plating with dead-lithium formation, particle swelling and cracking with SEI on
cracks, and stress-driven loss of active material. Cells differ by log-normal multipliers
on the mechanism rates (manufacturing variability; SEI diffusivity ×LogN(ln 4, 0.35),
plating ×LogN(ln 0.3, 0.4), dead-lithium decay ×LogN(ln 100, 0.3), LAM ×LogN(ln 2, 0.4),
cracking ×LogN(ln 1.5, 0.3)) and by their protocol.

Each cell runs 5 segments × 50 cycles. Per segment: ambient temperature, CC charge rate,
then CV to C/20, discharge 0.5C to 2.5 V. There is a 30-minute rest at each new
temperature, and a reference test (RPT, 25 °C, C/20 discharge) before the first segment
and after every segment.

| Split | Cells | Protocol |
|---|---|---|
| train | 150 | every segment T ~ U(10, 40) °C, charge ~ U(0.3, 1.0) C |
| val | 30 | same |
| test_id | 50 | same |
| test_ood | 30 | segment 3 at 0–6 °C or 44–50 °C, segment 5 at 1.1–1.4 C (both in the forecast horizon) |

Measurement noise: capacity and RPT 2.5 mAh, coulombic inefficiency 1e-5; one fixed
realisation per cell. Failed or incomplete simulations are dropped and reported.

## 3. Task and metric

- **Input:** cycles 1–50 (segment 1: discharge capacity and coulombic inefficiency), RPT0
  and RPT1, and the full future protocol. No observation from cycle 51 on.
  `tests/test_forecast.py` checks that changing any future observation leaves every
  model's inputs unchanged.
- **Target:** discharge capacity of cycles 52–250, excluding the first cycle of each
  segment (196 cycles), and RPT capacities 2–5.
- **Primary metric:** per-cell RMSE of the capacity forecast over the 196 target cycles, in
  % of nominal capacity. Secondary: RPT RMSE, MAE, absolute error at cycle 250.
  Stochastic models: per-cell RMSE averaged over 3 seeds (expected single-model
  performance); the seed-ensemble forecast is reported separately.

## 4. Models

Fleet models share an event-driven simulator (`birn.forecast.fleet`): global parameters
learned on the training fleet, a latent vector per cell.

| Group | Model | Description |
|---|---|---|
| non-hybrid | `curve` | classical per-cell fit `q = a + b√n + c n` on the early window, extrapolated (ignores the protocol) |
| non-hybrid (physics) | `phys` | fleet physics: parabolic SEI (Arrhenius), plating per charge (Arrhenius, I^α), LAM (Arrhenius, I^β), temperature-dependent observed capacity, per-cell latent multipliers |
| non-hybrid (black box) | `gbt` | gradient-boosted trees, direct multi-horizon: early-window features + cumulative future-protocol features (Arrhenius-weighted time at 5 activation energies, cold-charge throughput, ...) |
| non-hybrid (black box) | `gru` | GRU encoder over early cycles, GRU decoder driven by the future protocol |
| non-hybrid (black box) | `neural` | neural ODE in the loss state (MLP loss rate and capacity), same latent machinery, no physics |
| hybrid | `ude_mlp` | universal differential equation: physics + MLP correction of the loss rate (non-negative) and of the observed capacity, per-cell embedding |
| hybrid (exotic) | `ude_kan` | the same with Kolmogorov–Arnold layers (radial-basis edge functions) |
| hybrid (exotic) | `ude_sparse` | sparse symbolic correction (SINDy-like): non-negative combination of 17 candidate loss-rate terms and 4 capacity terms, L1 penalty |
| hybrid (exotic) | `ude_seq` | `ude_mlp` whose per-cell latents come from a recurrent (GRU) encoder that reads the whole early cycle sequence (capacity, inefficiency, position) as well as the summary features |
| hybrid | `phys_gbt` | stacked: gradient-boosted trees on the residual of the physics forecast (cross-fitted on 5 folds of the training cells) |
| hybrid | `ens_hybrid` | mean forecast of the five hybrid models' seed-ensembles (defined before evaluation) |

**Latents.** `map`: free per training cell, then at test time a MAP fit on the early window
with the empirical prior of the training latents. `amortized` (exotic, neural-process-like):
an encoder maps early-window features to the latents and is trained end to end on full
trajectories, so the model is trained exactly as it is used. `sequence` (`ude_seq` only):
the amortized encoder plus a GRU over the 49 early cycles. Chosen per model on validation
(`ude_seq` always uses `sequence`).

## 5. Training and tuning

- Fleet models: full-batch Adam (cosine schedule from 1e-2, 3000 steps), Gaussian
  likelihood with the measurement noise for capacity and RPT, and an inefficiency term
  whose scale is tuned (`sig_eps` ∈ {unused, 1e-4, 2e-5}). The checkpoint with the best
  validation forecast RMSE (every 250 steps) is kept.
- Grids (`benchmarks/forecast/run.py`): phys 6, neural 4, ude_mlp 8, ude_kan 4, ude_sparse
  8, ude_seq 4, gbt 8, phys_gbt 8, gru 8 configurations; the configuration with the lowest
  mean validation RMSE is frozen (seed 0).
- Final runs: frozen configurations, seeds 0–2 for every model whose training depends on a
  random seed (all except `curve` and `gbt`), trained on `train` (149 usable cells) and,
  for every model, on nested subsets of 37 and 75 training cells (data efficiency; subset
  permutation seed 12345).

## 6. Pre-registered hypotheses (`benchmarks/forecast/forecast_summary.py`)

**Advantage of A over B:** paired over test cells, A's mean RMSE ≥ 10 % lower and the 95 %
bootstrap CI (10,000 resamples) of mean(A − B) below 0. Group representatives are chosen on
validation (mean validation RMSE of the final full-data runs, averaged over seeds): best
hybrid among {ude_mlp, ude_kan, ude_sparse, ude_seq, phys_gbt, ens_hybrid}; best non-hybrid
among {curve, phys, gbt, gru, neural}; best black box among {gbt, gru, neural}. The test
sets are never used to choose anything.

| | Comparison | Supported if |
|---|---|---|
| **F1** | best hybrid vs best non-hybrid, test_id | advantage |
| **F2** | best hybrid vs best non-hybrid, test_ood | advantage |
| **F3** | best hybrid vs physics only (`phys`) | advantage on test_id and test_ood |
| **F4** | best hybrid vs best black box | advantage on test_id and test_ood |
| **F5** | data efficiency: the hybrid and black box selected above, both retrained on 37 cells, test_id | advantage |

Descriptive: all pairwise comparisons, RPT and end-of-horizon errors, KAN vs MLP, sequence
vs summary encoder, the terms retained by the sparse library, amortized vs MAP latents (from
tuning), seed ensembles, hybrid vs physics with 37 cells, results with 75 cells.

## 7. Tuning results and freeze

**Data generated.** 260 cells simulated; the per-cell wall times recorded for 258 of them
add up to 9.5 hours (partly with three processes sharing two cores). Attrition, by
the rule in §2 (failed or incomplete simulations are dropped):

| Split | Simulated | Usable | Dropped |
|---|---|---|---|
| train | 150 | 149 | 30020 (solver error) |
| val | 30 | 30 | — |
| test_id | 50 | 50 | — |
| test_ood | 30 | 27 | 33006 and 33013 (stopped in segment 5 at 1.25 C, after 206 and 234 cycles; 33013 had fallen to 1.8 Ah), 33025 (solver error: protocol step infeasible) |

The dropped OOD cells are among the most damaged ones (cold segment 3 followed by fast
charging), so the evaluated OOD set is biased towards milder cells. This is reported, not
corrected: a forecast for a cell the simulator itself cannot finish has no target.

**Validation RMSE (% of nominal, seed 0) of every configuration tried.** Best first; the
first entry of each row is frozen in `configs/forecast/forecast_v1_selection.json`.

| Model | Configurations | Validation RMSE | Frozen configuration |
|---|---|---|---|
| neural | 4 | 0.144, 0.153, 0.377, 0.485 | amortized, σ_ε 1e-4, L2 1e-3 |
| ude_mlp | 8 | 0.146, 0.147, 0.149, 0.160, 0.414, 0.432, 0.440, 0.444 | amortized, σ_ε 1e-4, L2 1e-4 |
| ude_seq | 4 | 0.151, 0.154, 0.158, 0.168 | sequence, σ_ε unused, L2 1e-4 |
| gru | 8 | 0.170 … 0.274 | hidden 32, lr 3e-3, weight decay 1e-2 |
| phys_gbt | 8 | 0.218 … 0.245 | lr 0.1, 31 leaves, L2 1 |
| ude_kan | 4 | 0.221, 0.237, 0.303, 0.330 | amortized, σ_ε 1e-4, L2 1e-3 |
| phys | 6 | 0.224, 0.245, 0.246, 0.713, 0.762, 0.774 | amortized, σ_ε 2e-5 |
| ude_sparse | 8 | 0.238 … 0.244 (amortized), 0.746 … 0.775 (MAP) | amortized, σ_ε unused, L1 0.1 |
| gbt | 8 | 0.368 … 0.451 | lr 0.1, 7 leaves, L2 1 |
| curve | 1 | 2.516 | — |

For reference, the training fleet loses a median 10.0 % of RPT capacity (5th–95th
percentile 6.1–18.7 %) and holding the last early value gives an RMSE of about 4.5 %.

**Observations from tuning (validation only).** Amortized latents beat MAP latents for every
fleet model (by a factor of 2–3); the neural ODE without physics and the UDE with an MLP
correction are about equal; physics alone, the KAN correction and the sparse library are
about equal to each other and worse than the MLP-based models.

**Changes made before the freeze (none after).**
1. `ude_seq` (sequence encoder) was added after the other models had been tuned on
   validation, as one more exotic hybrid; it was tuned on the same validation set.
2. `phys` and `phys_gbt` were moved into the 3-seed group, because their amortized encoder
   (and, for `phys_gbt`, the physics fits it stacks on) depend on the seed.
3. `curve` was scored on validation (it has no hyperparameters).
4. The generation was interrupted twice by restarts of the computing environment and
   resumed by the resumable generator (no cell was simulated twice in the final data).

No test forecast had been computed when this section was written.

## 8. Limitations known before evaluation

- One chemistry and one simulator; the cell-to-cell variation is in rates only.
- 150 training cells and 250 cycles per cell; real fleets are noisier (temperature drift,
  calendar ageing between tests, measurement artefacts).
- Forecasts assume the future protocol is known.
- All models are small (CPU, about an hour of tuning per family).
