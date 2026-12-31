# electrochem-v1 — results

_Run 2026-12-31. Selection frozen in `6c7fbb2`; the test set was scored once afterwards. Protocol
`docs/ELECTROCHEM_PROTOCOL.md`, models `docs/ELECTROCHEM_MODELS.md`, decisions D-0055, D-0056.
260+ fits, 8.3 CPU-minutes, no failures. Outputs, outside Git: `artifacts/electrochem/electrochem-v1/`._

## 1. Answer

1. **Reactor states: no demonstrated benefit.** Beyond the same electrochemical model, they give
   changes of +0.1, -0.8 and -1.5 mV against matched bases. No interval over cells excludes zero.
2. **A trainable electrochemical reactor does help.** Letting its charge inventory depend on
   protocol and age lowers the test error from 31.3 to 22.1 mV (all six cells). This is the useful
   physical idea here, and it needs one compartment, not a network.
3. **It is not the best predictor.** A GRU (16.2 mV) and a plain spline regression with
   protocol interactions (18.6 mV) beat every reactor model. Criterion V1 fails.
4. **Capacity:** the reactor bank equals a polynomial of the same size and, for Li-S, persistence.

## 2. Pilot reproduction

All seven voltage scores and four capacity scores agree with the supplied files to 4e-9 mV and 1e-11
or better; checksums match. This part is Carlos's pilot. Everything below is new.

## 3. Voltage on six unseen NMC811 cells (MAE in mV)

| Model | Type | Numbers fitted | Validation | **Test** | Test RMSE | Final 10 % of time |
|---|---|---|---|---|---|---|
| gru8 (N*) | neural | 417 | 15.4 | **16.2** | 30.7 | 67 |
| spline_cross | nonreactor | 117 | 17.2 | 18.6 | 35.3 | 80 |
| **H1_inventory (R*)** = E1 + B + C + S | reactor | 22 + 18 | 19.0 | **20.4** | 36.5 | 81 |
| MLP 16-16 | neural | 433 | 20.2 | 20.5 | 35.3 | 76 |
| E1_matched16_scaled | control for H1 | 29 + 11 | 20.9 | 21.9 | 37.4 | 80 |
| E1_inventory | electrochemical reactor | 13 + 11 | 21.0 | 22.1 | 38.0 | 81 |
| BIRN_cross | pure reactor network | 99 + 7 | 26.4 | 28.0 | 49.4 | 110 |
| H_learned | reactor | 22 + 9 | 28.2 | 30.1 | 54.6 | 121 |
| E0_matched18 | control for H_learned | 31 | 29.1 | 30.9 | 55.3 | 123 |
| H_fixed (pilot hybrid) | reactor | 22 | 29.2 | 31.1 | 55.3 | 123 |
| E0 (reference) | electrochemical reactor | 13 | 29.5 | 31.3 | 55.7 | 123 |
| BIRN_BCS | pure reactor network, learned | 17 + 7 | 32.9 | 33.8 | 60.3 | 127 |
| P8 / B / S / C learned | single reactors | 12-14 | 35.0-37.4 | 36.1-39.2 | | |
| linear_time | nonreactor | 8 | 38.3 | 39.5 | 74.0 | 132 |

The full list (35 models, three seeds where stochastic) is in `voltage_test.json`.

![test errors](../artifacts/electrochem/electrochem-v1/figures/fig3_test_errors.png)

| Test cell | E0 | E1 | H1 | gru8 |
|---|---|---|---|---|
| G1-Cell3 | 29.5 | 26.4 | 21.3 | 18.6 |
| G1-Cell6 | 29.4 | 19.4 | 14.6 | 12.7 |
| G2-Cell5 | 35.0 | 30.9 | 29.5 | 25.3 |
| G3-Cell3 | 30.8 | 15.9 | 16.8 | 17.1 |
| G3-Cell6 | 34.4 | 18.5 | 18.9 | 9.6 |
| G4-Cell5 | 28.7 | 21.2 | 21.2 | 13.7 |

### Registered comparisons

| | A | B | A - B, mV (95 % over cells) | Cells better | Outcome |
|---|---|---|---|---|---|
| **V1** H1 vs E0 | 20.4 | 31.3 | -10.9 [-13.9, -7.8] | 6 of 6 | 35 % lower |
| **V1** H1 vs gru8 | 20.4 | 16.2 | +4.2 [+1.7, +6.9] | 1 of 6 | **fails**, so V1 fails |
| **V2** H1 vs E1_matched16_scaled | 20.4 | 21.9 | -1.5 [-3.2, +0.2] | 4 of 6 | not supported |
| **V2** H_learned vs E0_matched18 | 30.1 | 30.9 | -0.8 [-2.0, +0.3] | 3 of 6 | not supported |
| **V2** H_fixed vs E0_matched9 | 31.1 | 31.0 | +0.1 [-0.2, +0.3] | 2 of 6 | not supported |
| descriptive: E1 vs E0 | 22.1 | 31.3 | -9.3 [-13.3, -5.5] | 6 of 6 | |
| descriptive: BIRN_cross vs spline_cross | 28.0 | 18.6 | +9.3 [+7.2, +11.9] | 0 of 6 | |

The 1.5 mV of H1 is the only hint in favour of reactor states. It misses the rule, and in the
leave-one-cell-out check it disappears (section 4). The pilot's 0.28 mV validation gain does not survive a matched basis.

![traces](../artifacts/electrochem/electrochem-v1/figures/fig4_traces.png)

## 4. What the models learned, and what limits them

- **Inventory.** E1 learns that transferable charge falls by about 11 % per 230 cycles in G1, by 9 %
  in G2, by 11 % in G4, and rises by about 3 % in G3, as the capacities of the training cells do.
  This is an effective ratio, not a separate measurement of lithium loss.
- **Kinetics are not identifiable.** Imposing u0 from 0.02 to 50 1/h and rho from 0.001 to 0.15 V h
  changes validation MAE by 0.004 mV. Nothing here is a measured exchange current or resistance.
- **Reactor rates are not unique.** H1 reaches the same error (19.0 +- 0.1) with different k and
  tau in each seed; two k often merge.
- **The error sits at the end.** E0 errs by 11-20 mV in mid discharge and by about 150 mV in the last 5 % of
  time. An oracle that knows each validation trace's own inventory would lower H1 from 19.0 to 15.1 and
  E1 from 21.0 to 17.5 mV, with a spread of only 1.6 % in capacity. That part cannot be predicted from metadata.
- **Leave one training cell out** (11 folds, no early stopping): spline_cross 28.7, H1 30.2, E1 30.3,
  E1_matched16 30.7, E0 35.2, H_fixed 35.2, gru8 77.3. States add nothing (30.2 vs 30.3). The GRU fails badly
  for three cells (332, 236 and 101 mV) without a validation set to stop training. Its advantage depends on early stopping
  and on having similar cells in training.
- **Leak check.** The last sample of each trace falls off the 30 s grid. Excluding it leaves the order
  unchanged: gru8 15.2, spline_cross 17.5, H1 19.2, E0 29.2.

![error along the discharge](../artifacts/electrochem/electrochem-v1/figures/fig5_error_vs_time.png)

## 5. Capacity 25 cycles ahead (points of the early reference)

| Model | NMC mean / median (6 cells) | Li-S mean / median (4 cells) | Validation NMC / Li-S |
|---|---|---|---|
| persistence | 1.02 / 0.80 | **3.02** / 3.13 | 1.38 / 58.5 |
| ten-point trend | 1.44 / 1.40 | 9.73 / 2.76 | 1.57 / 41.6 |
| ridge on 20 lags | 1.16 / 1.14 | 3.60 / 1.88 | 1.39 / 56.5 |
| ridge + charge ratio | 1.12 / 1.08 | | 1.17 / |
| matched polynomial | **0.98** / 0.93 | 3.98 / 1.63 | 1.20 / 52.9 |
| GRU | 0.99 / 0.96 | 6.52 / 1.83 | 1.21 / 42.8 |
| reactor bank, fixed | 0.99 / 0.93 | 3.24 / 1.84 | 1.20 / 56.4 |
| reactor bank, learned | 1.00 / 0.99 | 3.23 / 1.92 | 1.24 / 56.0 |

**C1 is met in form and not in substance.** Against the comparators chosen on validation the learned bank
is 11 % better for NMC (ridge + ratio, 4 of 6 cells) and 67 % better for Li-S (trend, 3 of 4). Those
comparators were poor choices. Against persistence the differences are -0.02 [-0.62, +0.62] (NMC) and +0.21 [-2.26,
+4.37] (Li-S), and against the polynomial +0.01 [-0.10, +0.10] and -0.75 [-2.82, +0.95]. For Li-S training
drives every time constant below one cycle, so the model keeps only the last value.

Learned reactor bank per test cell: NMC G1-Cell3 0.003, G1-Cell6 0.049, G2-Cell5 12.8, G3-Cell3 6.0, G3-Cell6 6.1,
G4-Cell5 6.1 mAh; Li-S B2 4.9, B5 49.3, B11 12.5, B13 16.7 mAh/gS (persistence 24.6, 13.2, 32.1, 29.8).

- **B8 (validation).** 361.9 at cycle 90, 729.9 at 115. The jump happens between cycles 94 and 95 and leaves no visible
  sign in the window. No model forecasts it (reactor bank error 111.6 points). B9: 0.3 points.
- **B5 (test)** had already activated inside its window. Models that extrapolate the rise fail
  (trend 32.8 points, GRU 22.0, reactor 8.7, persistence 2.3).
- **Flags.** Removing the 13 NMC training windows that touch `check_ratio` cycles changes errors by 0.04-0.12 points. No evaluation window is flagged.

![capacity](../artifacts/electrochem/electrochem-v1/figures/fig6_capacity.png)
![Li-S activation](../artifacts/electrochem/electrochem-v1/figures/fig7_lis_activation.png)

## 6. Cost

| | Fit, CPU-s | Prediction, us per sample | Peak process memory, MB |
|---|---|---|---|
| E0 | 0.4 | 0.14 | 239 |
| spline_cross | 0.4 | 0.32 | 243 |
| H1_inventory | 3.9 | 0.31 | 277 |
| gru8 | 7.4 | 0.27 | 251 |

Fits include part of the compilation; memory is mostly the JAX runtime. No ODE solver is called:
all states have closed-form steps. Budgets: 400 steps with a closed-form head, 3000 for the networks.

## 7. Does the chemistry justify a more complex reactor model?

Not with these data. Every discharge is at 1C and nearly constant current, so transport and
reaction time scales cannot be separated from elapsed time. More compartments would only add
unidentifiable constants. What would make a reactor model testable: several discharge rates,
rests or pulses in the same cells, and for Li-S, voltage curves. The gap that remains is the
capacity of the individual cell, best closed by one early measured capacity as an input.

## 8. Limits and data

- Six NMC and four Li-S test cells; group, protocol and manufacturing are confounded. Intervals over
  so few cells are exploratory.
- Scores are conditional on observed discharge times; time to cutoff was not predicted.
- Validation cells were used for tuning, early stopping and two documented amendments, and had been used by the pilot.
- GRU 8 and the smallest ridge penalty lie on the edge of their grids. Larger networks were not tried.
- Li-S observations begin at cycle 71, and test cells were selected by survival in the source.
- Not run: PINN (the charge balance is already exact), free-running time to cutoff.
- Sources: Uppaluri et al., Data in Brief 61, 111787 (2025), article CC BY-NC 4.0, no separate data licence found; Di et al.,
  Zenodo 21623641 (2026), CC BY 4.0. As described in the supplied file; not opened here (offline).
  Data stay outside Git; check redistribution rights before publishing them.

## 9. Reproduction (Anaconda Prompt)

Extract `BIRN_Offline.zip` so that `data\raw\electrochem\data\Cells.csv` exists.

```
cd /d C:\Users\humbe\OneDrive\Documents\Claude\BIRN
git switch feat/electrochem-reactors
python -m pip install -e . --no-deps --no-build-isolation
python data\raw\electrochem\run_pilot.py
python -m pytest -q tests/test_electrochem.py
python benchmarks/electrochem/architecture.py
python benchmarks/electrochem/validate.py
python benchmarks/electrochem/capacity_run.py valid
python benchmarks/electrochem/test_once.py freeze
python benchmarks/electrochem/diagnostics.py
python benchmarks/electrochem/test_once.py score
python benchmarks/electrochem/capacity_run.py test
```

`run_pilot.py` overwrites its own validation folder; keep a copy. The scoring scripts refuse to run
twice while their result files exist. `report.py` also measures memory through `/proc` and needs Linux.
