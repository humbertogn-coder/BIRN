# electrochem-v1 — protocol

_Written 2026-12-31 before any new model was fitted. Configuration
`configs/electrochem/electrochem_v1.json`; code `src/birn/electrochem`,
`benchmarks/electrochem`; decision D-0055. Equations: `docs/ELECTROCHEM_MODELS.md`._

## 1. Questions

1. Do reactor states improve voltage prediction on unseen Li metal-NMC811 cells beyond the same
   electrochemical model with an ordinary regression head?
2. Can reactor arrangements predict capacity 25 cycles ahead in Li metal-NMC811 and Li-S from an
   early window?

## 2. Data and split

Measured tables supplied offline by Carlos (`BIRN_Offline.zip`, checksums verified), kept in
`data/raw/electrochem` outside Git. Sources and licences: `ELECTROCHEM_RESULTS.md` §8. The physical
cell is the unit. NMC811 11 / 6 / 6 and Li-S 7 / 2 / 4 cells (train / valid / test), as supplied.
Nothing is interpolated or deleted. The 24 missing NMC discharge capacities stay blank. The supplied
pilot had already used validation data. The supplied tables were audited with test rows filtered
out; no test value was printed or plotted.

## 3. Voltage task

Input at time t: protocol, design group, cycle age, elapsed time and applied current up to t. Every
trace starts from reset states. Scoring uses the observed discharge times (conditional
prediction). The recorded end time and measured voltage are never inputs.

| Set | Models |
|---|---|
| Pilot, unchanged, penalty 1e-5 | linear_time, B_fixed, C_fixed, S_fixed, **E0**, E0_no_losses, H_fixed |
| Reactor | P4/P8/P16_fixed; B, C, S, P8 learned; BIRN_BCS (pure reactor network, learned rates); BIRN_BCS_inventory; E0_tuned; E0_kinetics; E1_inventory; E2_depletion; H_learned; H1_inventory |
| Nonreactor | linear_tuned, spline, spline_cross (interactions with protocol and age), E0_matched9 (same 22 coefficients as H_fixed), E0_matched18 (31 numbers, as H_learned), MLP 4 / 16 / 16-16, GRU 4 / 8 |
| Control for H1 only | E1_matched16 (same electrochemical model, spline terms in place of states) |

E0 itself is a one-compartment reactor and the reference. E0_matched* replace only the reactor states.

- Rates: Adam (0.03, 400 steps) with the linear head solved in closed form inside the loss; bounds
  k 0.05-20, tau 0.005-1 h. Seed 0 starts at the pilot constants, seeds 1 and 2 at random rates.
- Ridge penalty {1e-6 ... 1e-2}. Neural models: AdamW, 3000 steps, weight decay {1e-3, 1e-1},
  three seeds. All gradient-trained models keep their checkpoint with the lowest validation MAE.
- Hyperparameters: lowest validation macro MAE averaged over seeds.

Score: MAE in mV, averaged over samples, then the four traces, then cells. Also RMSE and the error in
the final 10 % of measured time.

## 4. Decision rules (project decisions, not literature standards)

R* = reactor model, N* = nonreactor model with the lowest validation MAE. Frozen, then the test is
scored once for all models; only these comparisons are primary:

- **V1 practical:** R* has at least 10 % lower test MAE than both E0 and N*, and is better in at
  least 4 of 6 test cells against each.
- **V2 reactor states:** H_learned against E0_matched18, H1_inventory against E1_matched16 and
  H_fixed against E0_matched9. States help if MAE is lower, at least 4 of 6 cells improve and the
  bootstrap interval over cells excludes zero.

Diagnostics, not selection: identifiability of u0 and rho; learned rates across seeds; half-step
convergence; an oracle using each validation trace's own inventory, to separate shape error from
unknown cell capacity; leave-one-training-cell-out for the finalists.

## 5. Capacity task

One forecast per held-out cell: NMC cycles 2-21 -> 46, Li-S 71-90 -> 115. Training windows roll by five
cycles inside training cells, consecutive finite values only, equal weight per cell, scale = median
of the first five values. Predictors: the 20 capacities and known protocol (charge rate and design
group for NMC; C-rate and sulfur loading for Li-S). Output: normalized change over 25 cycles.
Origin cycle and window age are not predictors.

Models: persistence, ten-point trend, ridge_lags, reactor_fixed (tau 1, 4, 12 and 3 x 4 cycles, batch
branch), reactor_learned (5 rates), matched_poly (seven Legendre moments, as many as reactor states),
GRU with 4 units; for NMC only, ridge_lags with historical charge-discharge ratio. The ridge penalty
is chosen by leave-one-**training**-cell-out, because two Li-S validation cells (one with the B8 jump)
cannot support tuning. The best nonreactor comparator is chosen on validation. Sensitivity: windows
touching `check_ratio` cycles removed from training.

Reported per cell, as absolute error in original units and in points of the reference; median and
mean; never averaged across chemistries. **C1:** the learned reactor bank is better than the best
nonreactor comparator by at least 10 % in mean error and in at least 4 of 6 (NMC) or 3 of 4 (Li-S)
test cells.

## Amendments after validation, before any test prediction (2026-12-31)

- **A1.** `E1_matched16` placed its spline knots on nominal throughput, while H1's reactor states
  run on the inventory-scaled clock. The control was handicapped. It is replaced by
  `E1_matched16_scaled`, on the same clock. Validation of the old version: 22.40 mV.
- **A2.** `spline_cross` (states x protocol) had no reactor counterpart. `BIRN_cross` and
  `BIRN_cross_inventory` give the reactor states the same interactions, with the same grids.
- **Check.** The last sample of each trace is taken at the voltage cutoff, off the 30 s grid. A
  recurrent model could detect it. All models are therefore also scored without the last sample.

## 6. Exclusions

No voltage model for Li-S, no temperature or rate extrapolation, no plating efficiency, no PINN
(a charge balance is already exact here, so a penalty for it adds nothing). No simulated curves.
