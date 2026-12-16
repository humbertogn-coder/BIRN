# forecast-v2 — protocol (improving the forecasts; confirmation on fresh cells)

_Frozen 2026-12-16 before any forecast of the new test cells was computed and while they were
still being simulated. Configuration `configs/forecast/forecast_v2.json`; model configurations
`configs/forecast/forecast_v2_selection.json` (identical to forecast-v1's frozen ones); runner
`benchmarks/forecast/run_v2.py`; analysis `benchmarks/forecast/forecast_v2_summary.py`.
Decision record D-0049._

## 1. Question

Carlos (2026-12-16): keep going on this route and modify architectures to improve the
forecasts. forecast-v1's test cells have now been seen, so they can no longer confirm anything.
forecast-v2 therefore (a) uses all forecast-v1 cells for development, (b) freezes the most
promising change, and (c) tests it, together with the v1 models, on **fresh cells simulated
with new seeds**. This also replicates v1's findings on cells that nobody has looked at.

## 2. Data

Same generator, chemistry, protocol ranges and noise as forecast-v1
(`docs/FORECAST_PROTOCOL.md` §2). The v1 cells are linked, not copied
(`artifacts/forecast/forecast-v2/cells/{train,val,test_id,test_ood}` → forecast-v1).

| Split | Role in v2 | Cells |
|---|---|---|
| train | training | 149 usable |
| val | checkpoint selection and model/ensemble selection | 30 |
| test_id, test_ood | development (seen; reported, not used to decide) | 50, 27 |
| **test2_id** | **confirmation, in range** (seeds 34000–34049) | 50 |
| **test2_ood** | **confirmation, out of range** (seeds 35000–35029) | 30 |

Failed or incomplete simulations are dropped and reported (same rule as v1).

## 3. Development (on v1 cells only; nothing below used the new cells)

Development numbers are mean per-cell RMSE (% of nominal) of `ude_mlp` on the 80 in-range
development cells (val + test_id) and the 27 OOD development cells, single runs unless stated.
v1 configuration, seeds 0–2: 0.138, 0.133, 0.137 in range; 0.816, 0.813, 0.808 OOD.

1. **Where the error is.** With the trained `ude_mlp`, latents fitted to each cell's *full*
   trajectory reproduce the target cycles to 0.022 (OOD 0.438; median 0.063), against 0.138
   when forecast from the early window. About 85 % of the in-range error is inference of the
   per-cell latents from 50 cycles, not model structure. The OOD residual is the two
   collapse cells (forecast-v1 results §4).
2. **Information ceiling.** Giving the encoder the true (log) mechanism multipliers of each
   cell, unknowable in practice, lowers the error only to 0.097 (OOD 0.744). Perfect
   identification would close about a third of the gap.
3. **Changes that did not help** (dev in range / OOD):
   - RPT voltage-curve features (1 mV noise; ΔV between RPT1 and RPT0, PCA): 6 components
     0.214 / 0.891, 1 component 0.141 / 0.830.
   - Extra early-capacity and inefficiency features: 0.127 / 0.806 and 0.150 / 0.813 (seeds
     0, 1); with encoder weight decay 1e-3: 0.126 / 0.795 (seed 0). Not robust.
   - Exponential moving average of the weights (0.995): 0.142 / 0.817, 0.133 / 0.818.
   - Correction inputs clipped to the training range: 0.138 / 0.854, 0.133 / 0.907 (OOD
     worse; the learned correction extrapolates better than a frozen one).
   - Encoder conditioned on the known future protocol: 0.236 / 1.039, 0.402 / 1.296 (strong
     overfitting with 149 cells).
   - Amortized simulation-based inference (encoder trained on 6000 cells simulated by the
     fitted hybrid, latents resampled from full-trajectory fits): validation 0.29–0.37; with
     the real cells added 0.16–0.20. Stopped; the simulated cells are more varied than the
     real ones and the encoder does not transfer.
4. **What helped: combining different architectures.** Equal-weight means of the seed
   ensembles of forecast-v1's final runs (3 seeds each), ranked by validation:

   | Combination | val | test_id | test_ood |
   |---|---|---|---|
   | `ude_mlp` alone (seed ensemble) | 0.114 | 0.119 | 0.799 |
   | **`ude_mlp` + `ude_seq` + `ude_kan` + `gru`** | **0.107** | 0.110 | 0.782 |
   | `ude_mlp` + `ude_kan` + `gru` | 0.107 | 0.108 | 0.796 |
   | `ude_mlp` + `ude_seq` + `gru` | 0.107 | 0.104 | 0.803 |

   The first row of the three was chosen by lowest validation RMSE (0.1070 vs 0.1071 and
   0.1074). Its members fail differently: physics-structured UDEs with three correction or
   encoder types, and a protocol-driven sequence model with no physics.

## 4. Frozen runs

All models use forecast-v1's frozen configurations, train on `train` and select checkpoints on
`val`. Seeds:

| Training cells | Models (seeds) |
|---|---|
| 149 | curve (1), gbt (1), phys (3), neural (5), gru (5), ude_mlp (5), ude_seq (5), ude_kan (5) |
| 37 (v1's nested subset) | phys, neural, gru, ude_mlp, ude_seq, ude_kan (3 each) |

Models are trained first and saved. Forecasts of all splits are computed only after every new
test cell exists (`run_v2.py predict` refuses earlier).

**Candidate (`ens_v2`).** Mean forecast of the seed ensembles of `ude_mlp`, `ude_seq`,
`ude_kan` and `gru`, with 5 seeds each at 149 cells and 3 at 37.

## 5. Pre-registered comparisons (on test2 only)

Advantage rule as in v1: A's mean per-cell RMSE at least 10 % lower than B's and the 95 %
bootstrap CI (10,000 resamples) of the paired mean difference below 0. "Single" = per-cell
RMSE averaged over seeds; "seed ensemble" = RMSE of the mean forecast over seeds. `bb_ens` =
the seed ensemble of `gru` or `neural`, whichever has the lower validation RMSE.

| | Comparison | Question |
|---|---|---|
| **V1** | `ens_v2` vs `ude_mlp` single, test2_id | does v2 beat v1's best single model? |
| **V2** | `ens_v2` vs `ude_mlp` seed ensemble, test2_id | does mixing architectures beat more seeds of the best one? |
| **V3** | `ens_v2` vs `bb_ens`, test2_id | does v2 beat an equally ensembled black box? |
| **V4** | `ens_v2` vs `bb_ens`, test2_ood | the same out of range |
| **V5** | `ens_v2` vs `ude_mlp` single, test2_ood | v2 vs v1's best single model out of range |

**Replication of forecast-v1 on fresh cells** (representatives chosen on validation among
single models: best hybrid among ude_mlp, ude_seq, ude_kan; best black box among gbt, gru,
neural):

| | Comparison | v1 outcome |
|---|---|---|
| **R1** | best single hybrid vs best single black box, test2_id | no advantage (F1) |
| **R2** | the same, test2_ood | advantage (F2) |
| **R3** | best single hybrid vs physics only, test2_id and test2_ood | advantage (F3) |
| **R5** | 37 training cells: the same hybrid vs the same black box, test2_id | advantage (F5) |

Descriptive: every model and seed ensemble on all splits; `ens_v2` vs `bb_ens` at 37 cells;
the development splits.

## 6. Limitations known before evaluation

- `ens_v2` reuses existing architectures; the development search found no single-model change
  that helps robustly. It costs 20 trainings instead of 5.
- The ensemble was chosen among 63 combinations on 30 validation cells; the fresh test cells
  are the guard against that selection.
- All v1 limitations hold (one chemistry and simulator, synthetic noise, known protocol).
