# criticism-v1 — protocol (model criticism on PyBaMM virtual batteries)

_Frozen 2026-12-12 before any evaluation result was fitted or inspected. Designs frozen in
commit `b57d755` before any evaluation world was simulated; this document, the decision
code and the calibrated thresholds are frozen in the following commit. Configuration:
`configs/criticism/criticism_v1.json`; designs `configs/criticism/criticism_v1_designs.json`;
calibration `configs/criticism/criticism_v1_calibration.json`. Code: `src/birn/criticism/`,
`benchmarks/criticism/`. Decision record: D-0043._

## 1. Question

`interrogation-v1` (D-0042) found that experimental design helps a lot when the model family
contains the truth and not at all when it does not, and that relaxing the rate laws was what
detected mis-specification. Carlos agreed (2026-12-12) to test this on more realistic virtual
batteries that we did not write ourselves. In plain words: **can a method, with few cells and
well-chosen tests, notice when the simple textbook ageing model is not enough, and say where
it fails, on PyBaMM batteries?** Do experiments designed for criticism notice it with fewer
cells than conventional or parameter-optimal experiments? Does measuring more (voltage-curve
diagnostics) beat designing better?

## 2. Ground truth (`birn.criticism.truth`, PyBaMM 26.12.0.0, separate environment)

Doyle–Fuller–Newman model, parameter set OKane2022 (LG M50, 5 Ah), PyBaMM's degradation
submodels. World types:

| Type | PyBaMM mechanisms | Textbook adequate? |
|---|---|---|
| `sei` | SEI, solvent-diffusion limited, with porosity change | yes (in family) |
| `plating` | SEI + lithium plating with fast dead-lithium formation (dead-lithium decay ~100x OKane2022, plating rate ~0.2x) | no (missing mechanism) |
| `cracking` | SEI + particle cracking, SEI on cracks, stress-driven loss of active material | no (missing mechanism) |

World prior: SEI solvent diffusivity ×LogNormal(ln 3, 0.5); SEI activation energy U(25, 55)
kJ/mol; plating rate ×LogNormal(ln 0.2, 0.5); dead-lithium decay ×LogNormal(ln 100, 0.3);
LAM and cracking rates ×LogUniform(1, 5) and (1, 3). Per-cell multipliers (sd 0.1, log) on
SEI, plating and LAM/cracking rates, fixed per world and cell index.

**Cell protocol:** 4 segments × 25 cycles; each segment one of 9 levels, T ∈ {10, 25, 40} °C ×
charge rate ∈ {0.3, 0.65, 1.0} C (CC to 4.2 V, CV to C/20), discharge 0.5C to 2.5 V. A 30-min
rest at each new temperature. A reference test (RPT, 25 °C: CC-CV charge, C/20 discharge
recorded, recharge) before the first segment and after each segment. Extrapolation targets
(typical cell, never used for fitting or design): 150 cycles at 5 °C/0.65C and 45 °C/0.3C.

**Measurement model (assumptions):** discharge and RPT capacities with Gaussian noise 2.5 mAh;
coulombic inefficiency (`1 − Q_d(n+1)/Q_c(n)`) with noise 1e-5 (high-precision coulometry);
RPT voltage with 1 mV noise. Noise of capacities and inefficiencies is re-estimated from each
campaign (MAD of second differences).

**Development decisions (seen only on development and calibration worlds):** PyBaMM's
"irreversible" plating with OKane2022 constants lost ~5 % in the first charge, and slow
dead-lithium formation made plating almost fully reversible (indistinguishable from `sei`),
hence the fast-decay plating world. In the plating worlds the plating loss was nearly
independent of charge rate between 0.65 and 1C and strongest at 10 °C; a textbook plating
law did not fit them, so plating is a missing mechanism here and the textbook model is
SEI-only. The first cycle of each segment (charged at 25 °C during the RPT) is not used.
The extension E5 (cold loss) was added to the library after the pilot plating fits.

## 3. Models (`birn.criticism.reduced`, JAX)

- **Textbook:** parabolic SEI with Arrhenius rate; fresh capacities at the three
  temperatures and at the RPT as nuisance parameters; per-cell latent multiplier (prior sd
  0.2); diagnostics LLI = κ ΔL, LAM = constant offsets.
- **Relaxed (BIRN-Physics style):** SEI growth `k A s^a I^b q^c` with free orders plus one
  generic extra lithium-consuming reaction `k_g A(T, Ea_g) I^β P^d` (free activation energy of
  either sign, current order and self-order).
- **Extension library** (generic candidate missing mechanisms, one amplitude each): E0
  constant loss per cycle; E1 current-driven loss accelerating with cycle count; E2 hot
  calendar loss (80 kJ/mol); E3 resistance growth (capacity lost mostly at low temperature);
  E4 loss of negative active material (diagnostics only); E5 cold loss per cycle
  (−50 kJ/mol). None is a PyBaMM mechanism.

Fits: Levenberg–Marquardt (`optimistix`), 3 starts, all terms as residuals with Gaussian
priors.

## 4. Designs (`birn.criticism.design`, frozen in `b57d755`)

| Strategy | Protocols (4 cells, nested; segment levels °C@C) |
|---|---|
| `conventional` | 25@0.65, 40@0.65, 10@0.65, 25@1 — each constant |
| `d_optimal` | pseudo-Bayesian D-optimal for the textbook parameters (32 prior draws): 40@0.3/10@0.3/25@0.3/40@0.3; 10@0.3/25@0.3/10@0.3/40@0.3; 40@0.3/25@0.3/10@0.3/40@0.3; 10@0.3/10@0.3/40@0.3/25@0.3 |
| `criticism` | maximises the prior-averaged sum of log information about each library amplitude (E0, E1, E2, E3, E5) with textbook parameters and latents as nuisance — the local power to detect each generic missing mechanism: 10@0.3/40@0.3/40@0.3/10@1; 40@0.3/25@0.3/10@1/10@1; 10@0.3/25@0.3/10@1/10@1; 40@0.3/40@0.3/40@0.3/10@1 |

Criterion values at 4 cells (criticism / D): conventional 39.7 / 109.2, D-optimal 38.8 /
115.3, criticism 44.6 / 113.8, random (mean of 100) 41.0 / 113.5.

## 5. Statistics and metrics

Per campaign (world, strategy, budget B ∈ {1, 2, 4}, noise replicate), for two observation
sets — `basic` (capacities, inefficiencies, RPT capacities) and `diag` (basic + voltage-curve
LLI, LAM_NE, LAM_PE from fitting the RPT curves with the electrode potentials; noise sds
5e-4, 2.6e-3, 1e-3 measured on calibration SEI cells):

- **library statistic** (primary): `cost_textbook − min_j cost_(textbook + E_j)`; the best
  `E_j` is the localisation;
- **relaxation statistic:** `cost_textbook − cost_relaxed`;
- **block misfit** of the textbook capacity residuals;
- **extrapolation RMSE** (percent of nominal capacity, typical cell, both targets) of the
  textbook, relaxed and best-extension models.

A test fires above its threshold: the 95th percentile, per budget, observation set and
design, over calibration `sei` campaigns (§7). Detection rate of a
world = fraction of its noise replicates that fire.

**Worlds:** evaluation 10 per type (seeds 2026121300 + i), 3 noise replicates; calibration
8 `sei` worlds with all designs, 5 noise replicates (plus `plating`, `cracking` and
`cracking_plating` calibration worlds with conventional cells only, used during development).

## 6. Pre-registered decision rules (`benchmarks/criticism/criticism_summary.py`)

Advantage of A over B (paired over worlds, 10,000 bootstrap resamples of the mean paired
difference): detection rate ≥ 0.15 higher with the 95 % CI above zero; RMSE ≥ 20 % lower
with the CI below zero.

- **Q1 criticism vs conventional** and **Q2 criticism vs D-optimal:** primary test (library,
  basic), `plating` and `cracking` worlds, B = 1, 2, 4 (6 comparisons each). Supported if
  the criticism design has the advantage in ≥ 4 and is never worse, with its false-alarm
  rate on evaluation `sei` worlds ≤ 0.10 at the budgets counted.
- **Q3 measure vs design:** library detection with `conventional` + `diag` vs `criticism` +
  `basic` (6 comparisons): "measuring beats designing" if the former has ≥ 4 advantages,
  "designing beats measuring" if the latter has ≥ 4, else "no clear difference".
- **Q4 relaxed extrapolation:** relaxed vs textbook RMSE, criticism design, `plating` and
  `cracking`, B = 2, 4 (4 comparisons): supported if ≥ 3 advantages.
- Descriptive: detection by every test, strategy and budget; false alarms; localisation
  (best extension by world type); extrapolation of all models.

**Stop rule:** if Q1 and Q2 are both not supported, criticism-oriented batch design is not
pursued further; if Q3 says measuring beats designing, the next step is better observables.

## 7. Calibration

Calibration used only calibration worlds (seeds 99300-99319). 360 fitted campaigns on the
8 `sei` worlds (3 designs × 3 budgets × 5 noise replicates), 0 failures, 1.2 s per
campaign; all three starts converged in 96 % of fits. Estimated / true noise:
capacity median 1.00 (5-95 %: 0.83-1.19), inefficiency
1.00 (0.84-1.24).

**Thresholds per design.** Thresholds pooled over designs gave unequal false alarms for the
library test on calibration `sei` worlds (conventional B=1: 0.00, d_optimal B=1: 0.05, criticism B=1: 0.10, conventional B=2: 0.00, d_optimal B=2: 0.03, criticism B=2: 0.12, conventional B=4: 0.00, d_optimal B=4: 0.00, criticism B=4: 0.15): the criticism design's protocols make the
textbook SEI law fit PyBaMM's SEI less well even without a missing mechanism. Each design is
therefore calibrated to its own 5 % (power compared at equal size). This was decided on
calibration worlds, before any evaluation campaign was fitted. Thresholds (basic / diag):

| Budget | Design | library | relaxation | block misfit |
|---|---|---|---|---|
| 1 | conventional | 3.70 / 3.67 | 2.32 / 2.14 | 1.86 / 1.85 |
| 1 | d_optimal | 6.52 / 6.39 | 3.85 / 4.14 | 0.07 / 0.08 |
| 1 | criticism | 7.65 / 7.59 | 2.55 / 2.77 | 1.66 / 1.66 |
| 2 | conventional | 2.42 / 2.71 | 2.33 / 2.97 | 1.86 / 1.87 |
| 2 | d_optimal | 6.62 / 6.50 | 5.10 / 4.54 | 1.89 / 1.98 |
| 2 | criticism | 7.41 / 7.27 | 5.57 / 5.72 | 3.11 / 3.11 |
| 4 | conventional | 3.30 / 4.88 | 4.95 / 3.97 | 1.81 / 1.91 |
| 4 | d_optimal | 5.72 / 5.63 | 6.07 / 6.35 | 1.96 / 1.99 |
| 4 | criticism | 13.79 / 13.98 | 10.70 / 11.41 | 3.52 / 3.44 |

With 40 null campaigns per cell of this table (8 worlds × 5 replicates), each threshold is
the interpolated 95th percentile and is itself uncertain; false alarms on the evaluation `sei`
worlds are reported and must be ≤ 0.10 for an advantage to count.

## 8. Limitations known before evaluation

- One parameter set (LG M50), one textbook family, two missing-mechanism types; the plating
  world is a PyBaMM configuration chosen in development (fast dead-lithium formation).
- Only 10 worlds per type: confidence intervals are wide.
- Thresholds are calibrated on one in-family type (`sei`).
- Voltage-curve diagnostics ignore overpotentials at C/20 (bias absorbed by κ and offsets).
- 100 cycles per cell; PyBaMM simulations are deterministic apart from the added measurement
  noise.
