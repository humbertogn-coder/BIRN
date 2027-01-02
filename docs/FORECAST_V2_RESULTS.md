# forecast-v2 — results (improving the forecasts; confirmation on fresh cells)

_Run 2026-12-16 from the frozen commit `379f6cd` (protocol `docs/FORECAST_V2_PROTOCOL.md`,
decision D-0049; outcome D-0050). 80 fresh cells simulated (3.3 h of recorded simulation
time). Usable: test2_id 50 of 50 and test2_ood 23 of 30; 7 OOD simulations stopped before
the end (35010, 35013, 35015, 35016, 35018, 35024, 35026). 48 models trained (5.5 h of
recorded training time, partly with three processes on two cores), 0 failed. Re-training
reproduced forecast-v1's numbers exactly in the 6 shared runs checked. After the freeze, the runner and analysis were fixed to load the fresh splits
(they had read only the v1 splits by default); no model, rule or comparison changed. Outputs
(Git-ignored): `artifacts/forecast/forecast-v2/` (`summary.json` pre-registered, `exploratory.json` post
hoc)._

## 1. Registered outcomes (fresh cells only)

Mean per-cell RMSE of the capacity forecast, cycles 52–250, % of nominal. Advantage = at least
10 % lower and the 95 % bootstrap CI of the paired difference below 0. `bb_ens` (chosen on
validation) = the 5-seed ensemble of `gru`.

| | Comparison | A | B | A lower by | 95 % CI of A − B | Outcome |
|---|---|---|---|---|---|---|
| **V1** | `ens_v2` vs `ude_mlp` single, test2_id | 0.132 | 0.161 | 18.3 % | [−0.047, −0.012] | **supported** |
| **V2** | `ens_v2` vs `ude_mlp` 5-seed ensemble, test2_id | 0.132 | 0.141 | 6.9 % | [−0.026, +0.008] | not supported |
| **V3** | `ens_v2` vs `bb_ens`, test2_id | 0.132 | 0.163 | 19.4 % | [−0.057, −0.006] | **supported** |
| **V4** | `ens_v2` vs `bb_ens`, test2_ood | 1.104 | 1.170 | 5.6 % | [−0.135, −0.006] | not supported (below 10 %) |
| **V5** | `ens_v2` vs `ude_mlp` single, test2_ood | 1.104 | 1.148 | 3.8 % | [−0.075, −0.017] | not supported (below 10 %) |

**Replication of forecast-v1** (single models; representatives chosen on validation: hybrid
`ude_mlp`, black box `gru`):

| | Comparison | A | B | A lower by | 95 % CI | Outcome | v1 |
|---|---|---|---|---|---|---|---|
| **R1** | hybrid vs black box, test2_id | 0.161 | 0.193 | 16.4 % | [−0.059, −0.005] | **supported** | F1 not supported |
| **R2** | the same, test2_ood | 1.148 | 1.205 | 4.7 % | [−0.124, +0.003] | not supported | F2 supported (narrowly) |
| **R3** | hybrid vs physics, test2_id / test2_ood | 0.161 / 1.148 | 0.307 / 1.254 | 47.6 % / 8.4 % | both below 0 | not supported (OOD below 10 %) | F3 supported |
| **R5** | 37 training cells, hybrid vs black box, test2_id | 0.337 | 0.435 | 22.4 % | [−0.164, −0.021] | **supported** | F5 supported |

**Plain reading.**

- **In range, the v2 ensemble is better.** It forecasts the fresh cells 18 % better than v1's
  best single model and 19 % better than an equally ensembled black box.
- **Most of that gain is ensembling, not mixing architectures.** Five seeds of `ude_mlp`
  alone get 0.141. Adding `ude_seq`, `ude_kan` and `gru` brings it to 0.132, a further 7 %
  that does not meet the rule.
- **Out of range, nothing meets the rule.** Two cells that collapse (§3) dominate the mean.
- **The data-efficiency advantage of the hybrids replicates.** So does their large in-range
  advantage over physics alone.
- **The in-range hybrid-versus-black-box result differs from v1.** On these cells the
  hybrid beat the black box (R1); on v1's cells they were equal. The true gap is probably
  somewhere between parity and about 16 %.

![v2 accuracy](../artifacts/forecast/forecast-v2/forecast_v2_accuracy.png)

_Dots: single models (mean over seeds); diamonds: seed ensembles; star: `ens_v2`. Bars: 95 %
bootstrap CI of each mean (not of the paired differences tested above)._

## 2. All models

| Model | val | test_id (dev) | test_ood (dev) | **test2_id** | **test2_ood** |
|---|---|---|---|---|---|
| **`ens_v2`** | 0.102 | 0.111 | 0.779 | **0.132** | **1.104** |
| `ude_mlp` 5 seeds | 0.109 | 0.120 | 0.792 | 0.141 | 1.125 |
| `ude_kan` 5 seeds | 0.116 | 0.140 | 0.768 | 0.166 | 1.140 |
| `gru` 5 seeds | 0.125 | 0.116 | 0.923 | 0.163 | 1.170 |
| `ude_seq` 5 seeds | 0.127 | 0.135 | 0.756 | 0.154 | 1.110 |
| `neural` 5 seeds | 0.137 | 0.135 | 0.926 | 0.183 | 1.243 |
| `phys` 3 seeds | 0.226 | 0.266 | 0.944 | 0.303 | 1.251 |
| `ude_mlp` single | 0.132 | | | 0.161 | 1.148 |
| `gru` single | 0.148 | | | 0.193 | 1.205 |
| `ude_kan` single | 0.149 | | | 0.196 | 1.169 |
| `neural` single | 0.150 | | | 0.196 | 1.252 |
| `ude_seq` single | 0.153 | | | 0.179 | 1.125 |
| `phys` single | 0.230 | | | 0.307 | 1.254 |
| `gbt` | 0.368 | | | 0.393 | 1.495 |
| `curve` | 2.516 | | | 2.284 | 2.905 |

With 37 training cells (test2_id): `ens_v2` 0.251; seed ensembles `ude_seq` 0.261,
`ude_mlp` 0.270, `ude_kan` 0.322, `gru` 0.357, `neural` 0.400, `phys` 0.469; single models
`ude_seq` 0.285, `ude_mlp` 0.337, `ude_kan` 0.373, `gru` 0.435, `neural` 0.442, `phys`
0.525. The ensemble against the `gru` ensemble at 37 cells: 29.7 % lower, CI [−0.176,
−0.037] (descriptive).

![v2 accuracy, 37 cells](../artifacts/forecast/forecast-v2/forecast_v2_accuracy_n37.png)

The fresh in-range cells are harder than v1's test cells for every model (`ude_mlp` single
0.161 vs 0.136; `gru` 0.193 vs 0.150). The ranking is stable; the absolute level is not.

## 3. Out of range: the collapses again

Two of the 23 usable OOD cells collapse during segment 5, both at 1.3 C. Cell 35002 (13 °C)
drops 30 % in one cycle and ends at 40 % of nominal; cell 35009 (21 °C) drops 37 % and ends
at 43 %. Every model misses both (RMSE 14.1–14.4 and 7.0–7.3). Together they contribute
0.93 of `ens_v2`'s OOD mean of 1.104. The seven OOD simulations that stopped early are
probably further cases of the same kind, so the evaluated OOD set again under-represents the
hardest cells. Medians of the per-cell OOD RMSE: `ens_v2` 0.206, `gru` 0.183, `ude_mlp`
0.215, `ude_seq` 0.254, `neural` 0.268, `phys` 0.320.

Post hoc, without the two collapse cells (21 cells, `exploratory.json`):

| Comparison | A | B | A lower by | 95 % CI | Rule met |
|---|---|---|---|---|---|
| `ens_v2` vs `gru` 5-seed ensemble | 0.195 | 0.248 | 21.3 % | [−0.125, +0.010] | no |
| `ude_mlp` vs `gru` (single) | 0.244 | 0.286 | 14.7 % | [−0.109, +0.019] | no |
| `ude_mlp` vs `neural` (single) | 0.244 | 0.335 | 27.0 % | [−0.147, −0.037] | yes |
| `ude_mlp` vs `phys` (single) | 0.244 | 0.367 | 33.5 % | [−0.187, −0.057] | yes |

Out of range and away from the collapses, the hybrids tend to be better, but the evidence is
weaker than in range and depends on the comparison.

## 4. Development summary

Development used only forecast-v1's cells (protocol §3). It showed that the in-range error
is dominated by inferring each cell's parameters from 50 cycles, and that seven single-model
modifications did not help: voltage-curve features, extra features, encoder weight decay,
weight averaging, clipped correction inputs, a protocol-conditioned encoder and a
simulation-trained encoder. The frozen change was the ensemble. Its in-range improvement
replicated on fresh cells (dev test_id 0.111, fresh 0.132; v1 best single 0.136 and 0.161).

## 5. Conclusions

1. **Best forecaster found: an ensemble of hybrid UDEs plus a GRU.** It is 18–19 % better in
   range than the best single model and than an equally ensembled black box, confirmed on
   fresh cells.
2. **Ensembling seeds does most of the work.** Diversity of architectures adds about 7 %,
   which the pre-registered rule does not count.
3. **Hybrids keep their large advantage with few training cells** (22 % for single models,
   30 % for ensembles at 37 cells) and over physics alone (≈ 48 % in range). Both replicate.
4. **Out of range there is no robust gain from any architecture.** The error is dominated by
   capacity collapses under fast charging that no model, hybrid or not, foresees. v1's
   narrow OOD advantage (F2) did not replicate.
5. **The next real improvement needs new information or new physics, not new layers.**
   Candidates: a porosity or resistance state that can produce collapses, additional
   measurements in the early window (e.g. pulse resistance), or more training cells. The
   data-efficiency curve still falls steeply at 149 cells.

## 6. Limitations

- One chemistry and simulator; synthetic noise; known future protocol.
- 23 usable OOD cells, mean dominated by 2; 7 OOD cells lost to simulation stops.
- The ensemble costs 20 trainings; the single-model comparison (V1) mixes ensembling and
  architecture, which V2 separates.
- The v1 test cells were used for development; only test2 results are confirmatory.
