# forecast-v1 — protocol (forecasting battery ageing with hybrid and exotic architectures)

_Frozen 2026-12-15 after tuning on validation and before any test forecast was computed.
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
| hybrid | `phys_gbt` | stacked: gradient-boosted trees on the residual of the physics forecast (cross-fitted on 5 folds of the training cells) |
| hybrid | `ens_hybrid` | mean forecast of the four hybrid models' seed-ensembles (defined before evaluation) |

**Latents.** `map`: free per training cell, then at test time a MAP fit on the early window
with the empirical prior of the training latents. `amortized` (exotic, neural-process-like):
an encoder maps early-window features to the latents and is trained end to end on full
trajectories, so the model is trained exactly as it is used. Chosen per model on
validation.

## 5. Training and tuning

- Fleet models: full-batch Adam (cosine schedule from 1e-2, 3000 steps), Gaussian
  likelihood with the measurement noise for capacity and RPT, and an inefficiency term
  whose scale is tuned (`sig_eps` ∈ {unused, 1e-4, 2e-5}). The checkpoint with the best
  validation forecast RMSE (every 250 steps) is kept.
- Grids (`benchmarks/forecast/run.py`): phys 6, neural 4, ude_mlp 8, ude_kan 4, ude_sparse
  8, gbt 8, phys_gbt 8, gru 8 configurations; the configuration with the lowest mean
  validation RMSE is frozen (seed 0).
- Final runs: frozen configurations, seeds 0–2 for stochastic models, trained on `train`
  (150 cells) and on nested subsets of 37 and 75 cells (data efficiency).

## 6. Pre-registered hypotheses (`benchmarks/forecast/forecast_summary.py`)

**Advantage of A over B:** paired over test cells, A's mean RMSE ≥ 10 % lower and the 95 %
bootstrap CI (10,000 resamples) of mean(A − B) below 0. Group representatives are chosen on
validation: best hybrid among {ude_mlp, ude_kan, ude_sparse, phys_gbt, ens_hybrid}; best
non-hybrid among {curve, phys, gbt, gru, neural}; best black box among {gbt, gru, neural}.

| | Comparison | Supported if |
|---|---|---|
| **F1** | best hybrid vs best non-hybrid, test_id | advantage |
| **F2** | best hybrid vs best non-hybrid, test_ood | advantage |
| **F3** | best hybrid vs physics only (`phys`) | advantage on test_id and test_ood |
| **F4** | best hybrid vs best black box | advantage on test_id and test_ood |
| **F5** | data efficiency: with 37 training cells, the same hybrid vs the same black box, test_id | advantage |

Descriptive: all pairwise comparisons, RPT and end-of-horizon errors, KAN vs MLP, the
terms retained by the sparse library, amortized vs MAP latents, seed ensembles, results with
75 cells.

## 7. Tuning results and freeze

TUNING_SECTION

## 8. Limitations known before evaluation

- One chemistry and one simulator; the cell-to-cell variation is in rates only.
- 150 training cells and 250 cycles per cell; real fleets are noisier (temperature drift,
  calendar ageing between tests, measurement artefacts).
- Forecasts assume the future protocol is known.
- All models are small (CPU, about an hour of tuning per family).
