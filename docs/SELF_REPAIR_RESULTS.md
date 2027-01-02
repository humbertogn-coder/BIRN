# self-repair-v1 — results

_Run 2026-12-30 from commit `63a705f` (protocol `docs/SELF_REPAIR_PROTOCOL.md`, D-0053; outcome
D-0054). 55.2 of 60 CPU-minutes. No failed runs. Data (Git-ignored):
`artifacts/recovery/self-repair-v1/`. Accuracy = sign accuracy in %, chance 50._

## 1. Answer

**Classification: negative evidence** for autonomous structural recovery as a computational advantage.

- Redistribution among survivors (R1, R2), the mechanism in the research question, gives
  -0.2 and +1.6 points.
- Replacing the lost compartment (R5) gives +12.1 points and meets all five pilot criteria;
  ten new seeds confirm +9.4. But the gain is **immediate, not a recovery over time**, equals plain
  mean replacement, and exists only if the compartment's trained parameters survive.
- The *unrepaired* fast-weight programmer with a similar loss of states (90.6) stays above the
  *repaired* Physarum network (85.4), at one tenth of the cost.
- One solid positive finding: most of the information **survives** the damage. A separate
  decoder reads 90 % where the trained readout gets 73 %.

## 2. Primary condition (2 of 10 nodes = 35 % of states, 38 % of connections; 10 steps)

| Arm | t = 0 | t = 10 | t = 100 | Gain over R0 at t = 10 (95 % CI) | By seed |
|---|---|---|---|---|---|
| intact | 92.9 | 91.2 | 78.1 | | |
| R0, no repair | 71.4 | 73.3 | 67.6 | | |
| R1 homeostatic | 71.3 | 73.0 | 67.2 | -0.2 [-0.3, -0.2] | -0.2, -0.2, -0.3 |
| **R2 budget (PR)** | 71.6 | 74.9 | 67.2 | **+1.6 [+1.0, +2.1]** | 1.9, 1.8, 1.0 |
| uniform rescaling | 70.3 | 71.8 | 66.4 | -1.4 [-2.2, -0.7] | all negative |
| **R5 local (PC)** | 86.3 | 85.4 | 68.7 | **+12.1 [+10.2, +13.9]** | 13.8, 12.4, 10.2 |
| R5, trained initial conductances | 80.3 | 79.7 | 66.8 | +6.4 [+4.9, +8.0] | 7.5, 5.1, 6.7 |
| R5, static parameters redrawn | 66.3 | 67.9 | 63.2 | **-5.4 [-7.4, -3.0]** | all negative |
| R5, spare with averaged parameters | 69.6 | 71.9 | 67.7 | -1.3 [-3.5, +0.8] | mixed |
| R6 = R2 + R5 | 86.2 | 83.3 | 65.6 | +10.0 [+8.5, +11.6] | worse than R5 |
| training-mean replacement | 87.9 | 85.3 | 69.6 | +12.1 [+10.1, +13.8] | 13.4, 12.8, 10.0 |
| random replacement | 80.3 | 80.9 | 66.4 | +7.6 [+5.0, +9.8] | 8.8, 9.0, 5.0 |
| zero state, small conductance | 61.0 | 62.5 | 61.6 | -10.8 [-12.0, -9.2] | all negative |

| Criterion | R2 | R5 |
|---|---|---|
| 1. at least +5 points | **no** | yes |
| 2. positive in all seeds | yes | yes |
| 3. intact loss at most 2 points | yes (1.1) | yes (0) |
| 4. under 50 % extra time | yes (+24 %) | yes (about 0 %) |
| 5. no deleted information | yes | yes |
| 6. accuracy rises with time | +3.3, of which R0 alone gives +1.9 | **no: -0.9 [-1.7, 0.0]** |
| stronger than mean replacement | no | no: +0.1 [-0.5, +0.6] |

Normalized recovery at t = 10: R2 0.09, R5 0.68. MSE: R0 1.03, R2 0.98, R5 0.43, mean 0.43. The
initial state of the node does not matter (equilibrium and neighbour average coincide), since nodes relax fast.

![recovery](../artifacts/recovery/self-repair-v1/figures/fig5_recovery.png)

**Confirmation (10 new training seeds, new episodes and masks).** R5 - R0 = +9.4 [+8.1, +10.7],
positive in 10 of 10. R5 minus mean replacement -0.5 [-1.2, +0.2]. R5 *falls* from t = 0 to
t = 10 in all ten (-1.7 [-2.0, -1.3]). R0 rises slightly in all ten (+1.5 [+0.8, +2.2]):
a small, real spontaneous improvement. Repaired Physarum 83.2 vs unrepaired fwp 89.8 (-6.6
[-7.9, -5.1]) and unrepaired Hebbian 85.2 (-2.0 [-4.6, +0.7]). The two families are not paired by mask.

## 3. Conventional models with about 20 % of units lost (t = 10)

| Model | States lost | Intact | No repair | Restart (static) | Mean | Mean accuracy over 0-80 % states lost: no repair / restart |
|---|---|---|---|---|---|---|
| **Physarum Hill** | 35 % | 91.2 | 73.3 | 85.4 (R5) | 85.3 | 71.4 / 81.7 |
| Physarum linear, rate 0.03 | 35 % | 89.9 | 64.8 | 79.2 (R5) | 82.5 | |
| fast-weight programmer | 38 % | 94.0 | 90.6 | 90.7 | 91.0 | 89.2 / 89.4 |
| Hebbian | 25 % | 92.1 | 87.0 | 86.5 | 86.2 | 79.8 / 80.8 |
| GRU, matched parameters | 14 % | 89.6 | 80.5 | 82.3 | 83.5 | 70.1 / 71.1 |
| LSTM, matched parameters | 17 % | 87.2 | 81.7 | 82.6 | 82.9 | 73.0 / 74.7 |
| GRU, matched states (35x parameters) | 20 % | 99.0 | 96.3 | 96.8 | 97.1 | 85.5 / 90.4 |

Physarum gains most from repair because it is hurt most by damage. At equal state loss it is,
unrepaired, about as fragile as the small GRU and LSTM; repaired, it reaches the Hebbian network.

![states](../artifacts/recovery/self-repair-v1/figures/fig4_states.png)

## 4. Information or access? (experiment E)

| | Old associations | Separate decoder on surviving states | New associations after damage | Old after new learning |
|---|---|---|---|---|
| Physarum intact | 91.2 | 92.0 | 56.4 | 83.9 |
| Physarum R0 | **73.3** | **90.0** | 52.9 | 63.1 |
| Physarum R5 | 85.4 | 91.0 | 57.3 | 75.2 |
| Hebbian intact / R0 | 92.1 / 87.0 | 87.6 / 84.9 | 72.4 / 70.6 | 76.5 / 71.5 |
| fwp intact / R0 | 94.0 / 90.6 | 92.3 / 90.4 | 89.7 / 86.1 | 76.4 / 73.2 |

Damage costs about 2 points of linearly decodable information and 18 points of access. Memory is spread
redundantly over the edges, and the trained path from conductances to answer breaks. The decoder is
trained offline on training episodes **for each known mask**: a diagnostic, not a repair.

A separate weakness: even intact, Physarum hardly learns a second set of associations (56 %). It
was trained on one set per episode, as were the others, but fwp reaches 90 %.

![old and new](../artifacts/recovery/self-repair-v1/figures/fig9_old_new.png)

## 5. Damage-aware training (F, 3 seeds, t = 10)

| | No repair | R5 / restart | Intact |
|---|---|---|---|
| Physarum, standard | 72.9 | 85.6 | 91.0 |
| **Physarum, node dropout** | **83.4** | 83.1 | 89.1 |
| Physarum, trained with restarts | 75.5 | 84.4 (static restart 85.1) | 89.7 |
| fwp, standard / node dropout | 90.2 / 91.5 | 90.4 / 91.5 | 94.2 / 94.3 |
| Hebbian, standard / node dropout | 86.8 / 88.4 | 86.1 / 87.9 | 91.6 / 93.0 |
| GRU (parameters), standard / node dropout | 80.7 / 81.1 | 82.6 / 79.9 | 90.4 / 83.4 |
| GRU (states), standard / node dropout | 96.1 / 97.4 | 96.8 / 97.4 | 99.0 / 98.9 |

Ordinary node dropout gives Physarum +10.5 points **with no repair mechanism**; R5 then adds
nothing. The recoverable part is a calibration problem that standard training solves.

## 6. Other experiments

- **Repeated damage (D).** One node every 10 steps up to five: R0 58.1, R2 58.9, R5 64.0. All five
  at once, same elapsed time: early 56.2 / 57.5 / 59.4, late 58.6 / 58.7 / 62.9. Repairing between
  failures helps by 1-5 points.
- **Targeted damage.** Removing the highest-flux node costs 11 points more than a random one (70.5
  vs 81.5). Highest conductance or centrality is close to random. With R5 the difference shrinks
  for one node but not for five (importance: 48.1, chance).
- **Topology (R3, partial).** Intact / R0 / R5: complete 91.6 / 71.5 / 85.2; small world
  89.9 / 69.8 / 77.2; modular 89.3 / 73.0 / 80.7, with 30-35 % of states lost. No clear topology effect without repair.
- **Regeneration (R4).** Growing dormant connections raises active edges from 21 to 47 and changes
  accuracy by 0.0 points (68.8 to 68.8), with 4 times the edge states.
- **Forgetting (A).** Above the trained delay Physarum falls from 92.6 (20) to 80.2 (100) and 76.0
  (200), slower than Hebbian, GRU and LSTM of matched size, much faster than fwp (94.3, 88.6).

## 7. Costs

Physarum 2.06 us per step and sequence (R2 2.56, R5 1.95, within noise of R0) against 0.17 fwp,
0.16 Hebbian, 0.14 GRU. Training: 22-31 CPU-s per Physarum seed against 5-14 s. Extra stored
numbers: R2 one, R5 none beyond the trained parameters, mean replacement 55, R4 117 edge states
per sequence. All runs were finite.
