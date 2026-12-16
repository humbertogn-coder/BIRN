# forecast-v1 — results (forecasting battery ageing with hybrid and exotic architectures)

_Run 2026-12-16 from the frozen commit `03c15cf` (protocol `docs/FORECAST_PROTOCOL.md`,
decision D-0047; outcome D-0048). Tuning 59 runs (3.6 h of recorded training time), final
runs 26 (2.2 h), data-efficiency runs 52 (1.7 h); 0 failed. Usable cells: 149 train, 30
val, 50 test_id, 27 test_ood (attrition in the protocol, §7). Outputs (Git-ignored):
`artifacts/forecast/forecast-v1/` (`summary.json` is the pre-registered analysis,
`exploratory.json` the post hoc checks of §5, from
`benchmarks/forecast/forecast_exploratory.py`)._

> **Update (2026-12-16, forecast-v2).** On 80 fresh cells, F5 (data efficiency) and the
> in-range part of F3 replicated; F2 (out-of-range advantage) did not; in range the
> hybrid beat the black box (F1 had found parity). See `docs/FORECAST_V2_RESULTS.md`.

## 1. Registered outcomes

Advantage rule: the hybrid's mean per-cell RMSE is at least 10 % lower and the 95 % bootstrap
CI of the paired difference lies below 0. Group representatives chosen on validation:
hybrid = `ens_hybrid` (validation 0.131), non-hybrid = black box = `neural` (0.148).

| Hypothesis | Comparison | Hybrid | Other | Hybrid lower by | 95 % CI of the difference | Outcome |
|---|---|---|---|---|---|---|
| **F1** | best hybrid vs best non-hybrid, test_id | 0.149 | 0.147 | −1.2 % | [−0.026, +0.030] | **not supported** |
| **F2** | best hybrid vs best non-hybrid, test_ood | 0.799 | 0.923 | 13.4 % | [−0.253, −0.004] | **supported** (narrowly) |
| **F3** | best hybrid vs physics only, test_id | 0.149 | 0.270 | 44.9 % | [−0.154, −0.093] | **supported** |
| | best hybrid vs physics only, test_ood | 0.799 | 0.948 | 15.7 % | [−0.251, −0.045] | (both splits) |
| **F4** | best hybrid vs best black box | as F1 and F2 | | | | **not supported** (fails on test_id) |
| **F5** | 37 training cells, hybrid vs black box, test_id | 0.256 | 0.397 | 35.6 % | [−0.205, −0.081] | **supported** |

Values: mean per-cell RMSE of the capacity forecast over cycles 52–250, in % of nominal
capacity (5 Ah). Stochastic models: per-cell RMSE averaged over 3 seeds.

**Plain reading.** With the full training fleet (149 cells) and conditions inside the training
range, the best hybrid models forecast as well as the best purely neural models, not better.
Hybrids are better in two situations: **with few training cells** (37 cells: about a third
lower error than the black boxes, and half the error of physics alone) and, more narrowly,
**under conditions outside the training range** (about 13 % lower error). Adding a learned
correction to the physics always helps a lot (F3): the compact physics alone is about twice
as wrong as the best hybrid within range.

![accuracy](../artifacts/forecast/forecast-v1/forecast_accuracy.png)

_Dots: mean per-cell RMSE; bars: 95 % bootstrap CI of each model's mean (not of the paired
differences tested above). The wide OOD bars come from two cells that no model forecasts
(§4)._

## 2. All models

| Model | Group | Validation | test_id | test_ood | RPT test_id | RPT test_ood | cycle-250 error test_id | cycle-250 error test_ood |
|---|---|---|---|---|---|---|---|---|
| `ens_hybrid` | hybrid | 0.131 | 0.149 | 0.799 | 0.189 | 0.371 | 0.199 | 3.212 |
| `ude_mlp` | hybrid | 0.135 | **0.136** | 0.812 | **0.174** | 0.381 | **0.169** | 3.237 |
| `neural` | black box | 0.148 | 0.147 | 0.923 | 0.201 | 0.563 | 0.171 | 3.405 |
| `ude_seq` | hybrid (exotic) | 0.152 | 0.152 | **0.788** | 0.183 | **0.354** | 0.191 | **3.200** |
| `gru` | black box | 0.160 | 0.150 | 0.954 | 0.197 | 0.560 | 0.198 | 3.476 |
| `ude_kan` | hybrid (exotic) | 0.160 | 0.176 | 0.828 | 0.235 | 0.417 | 0.231 | 3.288 |
| `phys` | physics | 0.230 | 0.270 | 0.948 | 0.319 | 0.567 | 0.340 | 3.307 |
| `phys_gbt` | hybrid | 0.240 | 0.264 | 1.121 | 0.312 | 0.671 | 0.367 | 3.692 |
| `ude_sparse` | hybrid (exotic) | 0.241 | 0.289 | 0.974 | 0.359 | 0.603 | 0.369 | 3.366 |
| `gbt` | black box | 0.368 | 0.383 | 1.330 | 0.416 | 0.828 | 0.501 | 3.761 |
| `curve` | baseline | 2.516 | 2.200 | 3.676 | 2.095 | 2.639 | 3.249 | 7.041 |

All columns are mean per-cell errors in % of nominal capacity; sorted by validation RMSE.

- **Protocol awareness is most of the gain.** The classical curve fit that ignores the future
  protocol is 15–16 times worse than the best models on test_id (2.20 vs 0.14).
- **The MLP corrections win; the exotic corrections do not.** The UDE with an MLP correction is
  the most accurate single model on test_id. The Kolmogorov–Arnold version is worse (0.176 vs
  0.136; paired CI [+0.024, +0.055], an advantage for the MLP by the same rule). The sparse
  symbolic library kept no term clearly (all non-negative weights below 3e-3, against an
  initial value of 3e-4, under the selected L1 penalty), so `ude_sparse` behaves like
  physics alone. Stacking trees on the physics residual (`phys_gbt`) gains almost
  nothing within range (0.264 vs 0.270) and is worse out of range (1.121 vs 0.948).
- **Sequence encoder.** Reading the whole early sequence with a GRU (`ude_seq`) does not beat
  the summary-feature encoder with 149 cells (0.152 vs 0.136 test_id; 0.788 vs 0.812
  test_ood, not significant) but is the best model with 37 or 75 cells (§3).
- **Latents.** In tuning, encoder (amortized) latents beat per-cell MAP fits by a factor of
  2–3 for every fleet model (protocol §7); every frozen fleet model uses them.
- **The fitted physics is a surrogate, not a mechanism.** Its parameters fit the data but
  are not physically interpretable: the SEI activation energy came out negative (about
  −14 kJ/mol in all 3 seeds). Plating has the expected sign (about −76 kJ/mol, faster when
  cold) with a charge-rate exponent of about 1.9.

## 3. Data efficiency (F5)

![sizes](../artifacts/forecast/forecast-v1/forecast_sizes.png)

| Training cells | ude_seq | ude_kan | ude_mlp | ens_hybrid | neural | gru | phys | phys_gbt | ude_sparse | gbt |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | **0.234** | 0.260 | 0.314 | 0.256 | 0.397 | 0.417 | 0.483 | 0.583 | 0.468 | 0.604 |
| 75 | **0.162** | 0.164 | 0.173 | 0.184 | 0.219 | 0.209 | 0.366 | 0.350 | 0.371 | 0.450 |
| 149 | 0.152 | 0.176 | **0.136** | 0.149 | 0.147 | 0.150 | 0.270 | 0.264 | 0.289 | 0.383 |

(test_id mean per-cell RMSE, % of nominal; curve 2.200 at every size.)

With 37 cells the physics-structured models need far less data: `ude_seq` reaches 0.234,
the black boxes 0.40–0.42. The gap closes as data grow; with 149 cells it is gone within
range. The trees stacked on physics (`phys_gbt`) overfit with few cells (worse than physics
alone at 37 cells).

## 4. Out-of-range conditions: where every model fails

Two OOD cells (33004 and 33017) carry most of the OOD error. Both end with segment 5 at
about 12 °C and 1.2–1.3 C. The 0.5C discharge capacity collapses in a single cycle (33004:
4.41 → 2.91 Ah at cycle 243; 33017: 4.31 → 2.74 Ah at cycle 246). The low-rate reference test
at 25 °C after the segment shows only a small loss (33004: 4.75 → 4.59 Ah). So this is a
rate- or transport-limited collapse at the cycling condition, not a loss of cyclable lithium.
The SEI porosity-change option, which can produce such knees in PyBaMM, is enabled in the
simulator; porosity was not checked directly.

Every model misses it (RMSE 5.4–7.5 % on these two cells for hybrids, black boxes and physics
alike). The compact physics has no state for porosity or resistance, so it cannot represent
this knee. One of the three OOD simulations that failed or stopped (protocol §7), cell 33013
(segment 5 at 10 °C and 1.25 C), collapsed in the same way at cycle 219 and kept falling to
1.8 Ah before the simulation stopped. The evaluated OOD set therefore *under*-represents the
hardest cases.

![failures](../artifacts/forecast/forecast-v1/forecast_ood_failures.png)

Typical cells (quartiles of the error of the three models shown), test_id and test_ood:

![examples](../artifacts/forecast/forecast-v1/forecast_examples.png)

## 5. Robustness checks (post hoc, not pre-registered)

The registered hybrid representative is an ensemble (5 hybrid models × 3 seeds); the
registered black box is scored as an average single model. Two checks of that asymmetry
(`exploratory.json`):

| Comparison (advantage rule as in §1) | test_id | test_ood |
|---|---|---|
| `ude_mlp` vs `neural`, single models | 7.5 % lower, CI [−0.028, +0.006], no | 12.0 % lower, CI [−0.189, −0.037], **yes** |
| `ude_seq` vs `neural`, single models | 3.3 % higher, no | 14.6 % lower, CI [−0.247, −0.030], **yes** |
| `ens_hybrid` vs `neural` seed-ensemble | 6.7 % higher, no | 12.8 % lower, CI [−0.246, +0.004], no |
| `ude_mlp` seed-ensemble vs `neural` seed-ensemble | 14.8 % lower, CI [−0.0386, −0.0025], **yes** | 12.8 % lower, CI [−0.196, −0.042], **yes** |
| `ude_mlp` seed-ensemble vs `gru` seed-ensemble | 6.0 % lower, no | 14.3 % lower, CI [−0.225, −0.056], **yes** |
| OOD without the worst cell: `ens_hybrid` vs `neural` | — | 18.4 % lower, CI [−0.255, +0.001], no |
| OOD without the worst cell: `ude_mlp` vs `neural` | — | 16.4 % lower, CI [−0.192, −0.036], **yes** |
| 37 cells, `ude_seq` vs `neural`, single models | 41.0 % lower, **yes** | 24.0 % lower, **yes** |
| 37 cells, `ens_hybrid` vs `neural` seed-ensemble | 26.9 % lower, **yes** | 15.3 % lower, **yes** |
| 75 cells, `ude_mlp` vs `neural`, single models | 20.9 % lower, **yes** | 21.0 % lower, **yes** |
| 75 cells, `ens_hybrid` vs `gru` seed-ensemble | 11.0 % higher, no | 10.0 % lower, no |

The reading is consistent. The data-efficiency advantage (F5) holds however the comparison
is made. The out-of-range advantage of about 12–15 % holds for the single UDE models against
both black boxes, but it is narrow for the registered equal-weight ensemble. That ensemble
is not the best way to combine hybrids: it includes the two weak hybrids (`phys_gbt`,
`ude_sparse`). The best within-range forecast overall is the seed-ensemble of `ude_mlp`
(0.119), 15 % better than the seed-ensemble of `neural` (0.140); this is post hoc.

By OOD type (12 cells with a cold segment 3 at 0–6 °C, 15 with a hot one at 44–50 °C), the
hybrids' gain comes from the cold cells: `ude_mlp` 0.50 vs `neural` 0.68. The hot cells are
about equal (1.07 vs 1.12, including the two collapse cells).

## 6. Conclusions

1. **Hybrid physics–ML models help where data are scarce.** With 37–75 training cells the
   UDE hybrids cut the forecast error by about 20–40 % against neural ODEs and GRU
   sequence models. This is the clearest and most robust result (F5).
2. **With enough data, a well-built black box catches up within range** (F1 not supported).
   A neural ODE with the same latent machinery is as good as the hybrids on 149 cells.
3. **Out of range, hybrids are moderately better (about 13 %), mainly for cold conditions**
   (F2, narrowly). Neither hybrids nor anything else predicts a regime that is absent from
   the training data and from the physics (the transport-limited capacity collapse of §4).
4. **"Exotic" components did not beat plain ones within range.** KAN layers were worse than
   MLPs; the sparse symbolic library found nothing; stacking trees on the physics residual
   added little. The ingredient that did matter is less visible: amortized (encoder)
   latents trained end to end, which beat per-cell fitting by 2–3×.
5. **The physics prior matters more than the correction architecture.** What limits the
   OOD forecasts is a missing mechanism (porosity or resistance growth), not network
   capacity. The natural next step is to add that state to the physics and test the same
   models again (`forecast-v2`, not started).

## 7. Limitations

- One chemistry and one simulator (PyBaMM DFN, OKane2022); cell-to-cell variation in rates
  only; synthetic noise. Nothing here is validated on measured cells.
- 149 training cells, 250 cycles; forecasts assume the future protocol is known.
- OOD attrition removes the most extreme cells (protocol §7); the OOD set has 27 cells and
  its mean is dominated by 2 of them.
- The registered hybrid representative is an ensemble; the robustness checks (§5) are post
  hoc.
- Small models on CPU; architectures were compared at one budget (3000 full-batch steps).
- The literature is not reviewed here (no internet access in this environment). UDEs,
  neural ODEs, KANs, SINDy and amortized inference are established methods; no novelty is
  claimed.
