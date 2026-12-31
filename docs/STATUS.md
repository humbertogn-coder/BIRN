# Status

_Last updated: 2026-12-31 — `electrochem-v1` completed on measured cells: reactor states add no demonstrated benefit over matched bases; a trainable charge inventory lowers voltage error from 31.3 to 22.1 mV; a GRU (16.2) and a spline regression (18.6) beat every reactor model (best 20.4). Capacity forecasts equal simple controls (D-0056, `docs/ELECTROCHEM_RESULTS.md`)._

## Summary

| Phase | State |
|---|---|
| 0 — Setup and prior art | Partially complete: repository, packaging, docs, CI file, local clone with GitHub remote configured. Pushed to the private repository on 2026-12-10 (10 branches; pull request into `main` not yet merged at the time of writing). Literature: an external search is recorded as `Reported`, nothing opened by a project member (D-0035). **Open:** open each reported source, scholarly-index search (gamma memory in particular), OSF record licence. |
| 1 — Mathematical core | Implemented and verified on Linux (Python 3.12/3.13) and native Windows 11 (Python 3.12). **Open:** tanks-in-series convection, additional kinetics. |
| 2 — Trainable fixed networks | Static and sequence reactor models, training loop, baselines, frozen pilot run. **Gate passed** (low bar: beat trivial baselines). BIRN is clearly weaker than MLP/GRU and than linear lag regression on temporal tasks. **Open:** estimator-style API. |
| 3 — Topology and comparison | Matched-budget comparison, long-budget check and fixed-kinetics screening completed (`phase3-comparison-v1`). **Gate (reporting) met.** H2 not supported in this setting; coupling between compartments did not help and sometimes hurt. |
| 3b — Quick fixes | Variable-projection training (closed-form readout) transformed BIRN: Friedman R² 0.72 → 0.95, NARMA-10 NRMSE 0.68 → 0.50 (N = 4) and 0.42 (N = 8). Feeding inputs to all species added nothing. **Caveat:** baselines were not given the same closed-form readout. |
| 3c — Fair re-comparison | All models trained with variable projection. BIRN ≈ Neural ODE and slightly better than MLP-16 on Friedman #1 (task at its noise ceiling); on NARMA-10 BIRN beats the parameter-matched GRU-4 but GRU-16 is >10× better (0.036 vs 0.42). The 3b advantage over baselines was mostly the training procedure. |
| 4 — Real-data benchmark | Data audited (`docs/DATA_AUDIT_SAKUU.md`); target changed with approval (D-0031); `phase4b-sakuu-forecast-v1` run on 23 cells. **BIRN-Physics is not distinguishable from the best baseline in any of the 8 settings and never better**; no model anticipates the capacity knee of an unseen design; nothing beats persistence for smoothed inefficiency. |
| 4a — BIRN-Physics go/no-go (synthetic) | Draft never frozen (D-0032); superseded by `aging-physics-v1` (D-0039). |
| Exploration | `docs/EXPLORATION.md`: screening of reactor families as reservoirs — a tanks-in-series (PFR-like) delay line is the best chemical reservoir tested (delay-3 NRMSE 0.007 vs 0.32 for the CSTR chain and 0.11 for an echo state network); nonlinear chemistries did not help on NARMA-10. Exploratory only. |
| 5a — Trainable tubular reactors | `phase5a-trainable-pfr-v1`: training residence times did not improve the tanks-in-series line (delay-10 NRMSE 0.66; NARMA-10 0.47); trained mixers 0.46 on NARMA-10; GRU-16 reaches 0.002 and 0.036. Dispersion of a finite tank cascade (spread ∝ 1/√N) is the limit. Details in `docs/EXPLORATION.md` §1b. |
| BIRN-Plant 0–1 | Specification `docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md`. Audit done; exact primitives in `birn.plant` (mixed tank and bank, causal interpolated delay, tanks in series, second-order batch map, mixer/splitter/separator). 183 tests pass (115 existing + 68 new). Exact update is 25–38× (forward) and 36–53× (gradient) faster than the adaptive solver on the same 32-tank line. **No learning result.** Phase 2 proposal approved by Carlos on 2026-12-10. |
| BIRN-Plant 2 — memory calibration | `plant-phase2-memory-v1`, 0 failed runs. Learned delay taps are the best model per feature read out on multi-lag recall but read from a 32-sample buffer; tank bank ≡ diagonal state-space model; **tanks in series lose to the discrete gamma memory** (recall K = 32: 0.45 vs 0.002); on NARMA-10 every linear operator stops at 0.384 and the GRU reaches 0.034 with 16 units. Closed-form units train in 0.6–0.9× the GRU's time. |
| BIRN-Plant 3 — primary outcome | `plant-phase3-hybrid-v1`, five confirmatory seeds, 0 failed runs. **Decision rule not met on either task.** NARMA-10: GRU-32 0.024, GRU-16 0.035, plant with explicit product units 0.085, with reaction units (candidate) 0.148, without interaction units 0.386, original BIRN 0.50. Delayed product: lag-product regression exact, candidate 0.0053 ≈ GRU-16. Reaction kinetics add no accuracy over explicit products and cost 12–18× more to train. Units recover the generating lags. |
| BIRN-Plant 4–7 | Not started; not justified by the Phase 3 outcome (D-0038). |
| Ageing physics study | `aging-physics-v1` (synthetic cells from known mechanisms; 7 models; 6 data fractions × 5 seeds; 3 noise levels; 4 extrapolation sets), 295/295 jobs, 0 failed. **Mechanistic model (rate laws known): E1, E2, E3 supported**; e.g. 0.27 pp in distribution with 10 cells (floor 0.27) and 0.23 pp at unseen temperatures vs 1.03 pp for the best neural model. **BIRN-Physics (rate laws learned): only E2 supported**; 0.49 pp with 10 cells, 1.06 pp at unseen currents with 100 cells (mechanistic 0.54). PINN fails all endpoints. E4 fails for all, mainly because of a protocol flaw (fixed loss scales; post hoc fix 2.77 → 0.46 pp for BIRN). Activation energies identified only through the population assumption (post hoc). D-0040. |
| Interrogation (batch design) | `interrogation-v1` (virtual batteries: 80 known, 40 with wrong-form rate laws, 40 with a missing mechanism; 5 design strategies × 4 budgets; noise estimated from data), 4800/4800 campaigns, 0 failed. **With correct models:** one D-optimal cell gives \|ΔEa\| 2.55 kJ/mol vs 3.99 for eight constant-matrix cells; Q1 and Q2 supported only in correctly specified worlds. **Under mis-specification:** no design advantage, overconfident intervals (coverage 0.28–0.39), missing mechanism attributed to crosstalk. Relaxed BIRN-Physics detects wrong rate laws (≥ 0.92) and extrapolates 35 % better in that case only (Q3, Q4 not supported). Stop rule: no adaptive phase. D-0041, D-0042. |
| Criticism on PyBaMM | `criticism-v1` (PyBaMM DFN, OKane2022: SEI-only, plating and cracking worlds; conventional, D-optimal and criticism designs; library, relaxation and residual tests; voltage-curve diagnostics). Missing mechanisms detected in 100 % of worlds from one cell by both designs that vary temperature within a cell; conventional constant cells need 2-4 (cracking 0.43/0.87/1.00). Q1-Q4 not supported (ceiling); criticism design gives ~3x stronger signal than D-optimal; diagnostics add nothing at realistic noise; plating and cracking both localised to "extra loss when cold"; false alarms 0-23 % vs calibrated 5 %. D-0043, D-0044. |
| BIRN-Hybrid (chemical layers in MLPs) | `hybrid-v1`: 30 models (chemical activations, A+B⇌P/equilibrium/catalytic/competitive interactions, residual chemical blocks; ReLU/Tanh/GELU/SiLU/Softplus/softsign, Padé rational, cubic, activation mixture, product/smooth-min/bilinear/polynomial interactions, residual GELU) × 13 synthetic problems, 5 seeds, 6 data fractions, OOD, high noise, two parameter budgets. H1–H7 not supported (H1 better 3 / worse 8; H5 1 / 4; residual chemical block 0 / 10); exact equivalences verified (second order = softsign, third order = ISRU, interaction limits = product and smooth minimum). D-0045, D-0046. |
| Hybrid forecasting on PyBaMM | `forecast-v1`: 260 PyBaMM DFN cells (OKane2022, all degradation mechanisms, 5 temperature/charge-rate segments × 50 cycles); forecast cycles 52–250 from the first 50 and the known protocol; 10 models (curve; physics; GBT, GRU seq2seq, neural ODE; UDE with MLP, KAN, sparse-library or GRU-sequence-encoder correction; physics + GBT residual) and a hybrid ensemble; tuned on validation, frozen (D-0047). Test RMSE (% of nominal), 149 cells: UDE-MLP 0.136, neural ODE 0.147, GRU 0.150, physics 0.270, curve 2.20. **F1, F4 not supported; F2 (OOD, 0.799 vs 0.923), F3 and F5 (37 cells: 0.256 vs 0.397) supported.** KAN and sparse-library corrections no better than MLP; amortized latents 2–3× better than per-cell fits. Two OOD cells collapse (transport-limited, 0.5C capacity −35 % in one cycle) and no model foresees it. D-0047, D-0048. |
| Hybrid forecasting v2 | `forecast-v2`: development on v1 cells (latent inference is ≈85 % of the in-range error; voltage features, extra features, encoder weight decay, EMA, clipped corrections, protocol-conditioned and simulation-trained encoders did not help). Frozen `ens_v2` (ude_mlp + ude_seq + ude_kan + gru, 5 seeds each) tested on 80 fresh cells: in range 0.132 vs ude_mlp single 0.161 (V1) and gru ensemble 0.163 (V3); vs ude_mlp 5-seed ensemble 0.141 not significant (V2); out of range 1.104, no advantage (two collapse cells). Replication: hybrid > black box in range (R1, unlike v1), F2 not replicated, F5 replicated (R5). D-0049, D-0050. |
| BIRN-Physarum | `physarum-v1`: adaptive transport networks vs GRU, plasticity and fast-weight controls on in-context association and switching regression, with state resets. M, H1-H3, H7 not supported. Equivalence with Hebbian memory proved and tested. D-0051, D-0052. |
| Self-repair | `self-repair-v1`: permanent node loss in Physarum and conventional networks; R1-R6 repair rules, forgetting, repeated and targeted damage, old/new memory, damage-aware training; 55.2 CPU-min. Negative; information survives (decoder 90 %) but access is lost (73 %). D-0053, D-0054. |
| Electrochemical reactors | `electrochem-v1`: measured Li metal-NMC811 voltage (23 cells) and +25-cycle capacity in NMC811 and Li-S (13 cells); 34 voltage models. V1, V2 not supported; C1 met only against weak comparators. D-0055, D-0056. |
| 5+ | Not started. |

No claim is made that BIRN or BIRN-Plant beats LSTM/GRU, predicts coulombic efficiency, or is novel.

## Environment

| Item | Finding |
|---|---|
| Agent workspace | Linux cloud VM, 2 CPU cores, 7.8 GiB RAM, no GPU, Python 3.13.18 |
| Carlos's computer | Windows x64; repository at `C:\Users\humbe\OneDrive\Documents\Claude\BIRN` with `origin = https://github.com/humbertogn-coder/BIRN.git` (private since 2026-12-09; all 10 branches pushed 2026-12-10) |
| GitHub | Not linked to the agent session; pushes are done by Carlos |
| JAX stack | jax/jaxlib 0.12.1, diffrax 0.7.2, equinox 0.13.8, optax 0.2.9; scikit-learn 1.9.1 (dev) |
| Python constraint | JAX 0.12.1 requires Python >= 3.12 (D-0003) |
| Web access | Not available to the agent. Carlos ran an external search on 2026-12-10 (D-0035); the dataset was downloaded manually (D-0031) |

## Phase 1 — mathematical core (unchanged since 2026-12-08)

All Phase 1 checks pass (analytic errors 1e-11–1e-16, RK4 order → 4, moiety drift
≤ 1.8e-15, open-system balance 1.4e-15, autodiff vs FD 4.9e-8). Full table and negative
results: see Git history of this file at commit `22d9482` and `docs/MATHEMATICS.md` §1–7.
Key caveat retained: **conservation is not accuracy** (any Runge–Kutta method conserves
linear invariants at any step size).

**Windows check (2026-12-08, Carlos's machine):** Windows 11 (10.0.26200), Python 3.12.16,
jax/jaxlib 0.12.1 CPU, clean tree at `22d9482`; pytest recorded 74 tests with no failures;
`examples/phase1_reference_checks.py` reproduced 61 of 63 metrics bit-for-bit versus Linux,
the other two (Tsit5 `A -> B` max errors, 7.887e-12) differ in the last bit (1.1e-16).

## Phase 2 — pilot results (`phase2-pilot-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; config `configs/phase2_pilot.json`, frozen in commit
`01b179e` before any test evaluation. Training runs at `01b179e`; reference baselines
recomputed at `4f0e11d` after a bug fix (D-0022). Outputs: `artifacts/phase2/`
(`summary.json`, per-run `results_*.json` with histories, `phase2_pilot_results.png`).
0 failed runs out of 70 trained models (40 BIRN; learning-rate grid included). Test metrics, mean ± SD over 3 seeds:

| Task (metric) | BIRN | BIRN-Linear | Neural baseline | Linear reference | Trivial |
|---|---|---|---|---|---|
| XOR (accuracy ↑) | **0.825 ± 0.001** | 0.498 ± 0.006 | MLP-16 0.985 ± 0.001 | logistic 0.557 | majority 0.494 |
| Friedman #1 (R² ↑) | 0.722 ± 0.021 | 0.713 ± 0.001 | MLP-16 0.932 ± 0.005 | ridge 0.710 | mean −0.007 |
| Delay-3 (NRMSE ↓) | 0.575 ± 0.016 | 0.664 ± 0.012 | GRU-4 0.039 ± 0.001; GRU-16 0.011 ± 0.001 | ridge 10 lags 0.003 | mean 1.000 |
| NARMA-10 (NRMSE ↓) | 0.684 ± 0.015 | 0.700 ± 0.005 | GRU-4 0.566 ± 0.010; GRU-16 0.331 ± 0.026 | ridge 10 lags 0.599 | mean 1.003 |

Parameters: BIRN/BIRN-Linear 69 (XOR), 101 (Friedman), 65 (sequence); MLP-16 65/193;
GRU-4 81; GRU-16 897. Mean training time per run: BIRN 67–163 s, MLP/GRU 3–4 s
(~20–50× cheaper). Solver check (same parameters, Tsit5 rtol 1e-9): max output difference
3.1e-5 (static) and 2.7e-6 (sequence); no metric changed in the reported digits.

**Gate (pre-registered):** passed — BIRN beats the trivial baseline on all four tasks.

### Interpretation (pilot scale; 3 seeds; short budgets)

- **H1, weak form — supported at toy scale.** The kinetics supply learnable nonlinearity:
  on XOR the linear-motif ablation stays at chance (0.498) while BIRN reaches 0.825 with the
  same parameter count, encoder and readout.
- **But the nonlinearity is weak.** On Friedman #1, BIRN (0.722) ≈ BIRN-Linear (0.713) ≈
  ridge (0.710); the MLP reaches 0.932. Consistent with the near-linear behaviour of
  mass-action networks at small concentrations (`docs/MATHEMATICS.md` §8).
- **Temporal tasks: BIRN learns, but poorly.** It beats the mean predictor, and the
  nonlinear motif helps on Delay-3 (0.575 vs 0.664), but a ridge on 10 input lags solves
  Delay-3 exactly (0.003) and beats BIRN on NARMA-10 (0.599 vs 0.684); a parameter-matched
  GRU-4 is far better on both. A chain of 4 CSTRs has smooth, fading memory kernels and
  represents a sharp delay poorly.
- **Optimization was not finished.** Best validation steps for BIRN were often near the end
  of the budget (e.g. XOR 1050–1250 of 1500), so these are budget-limited results, not
  capacity limits. Equal budgets were applied to all models.
- **Cost.** Adaptive integration makes BIRN training ~20–50× slower than MLP/GRU here.

### Negative results and limitations found in Phase 2

- Fixed-step RK4 diverged during training because learned doses made the system stiff
  (NaN at step 352 in calibration); training now uses adaptive Tsit5 (D-0020).
- At initialization the nonlinear motif is nearly affine (relative deviation 2.7e-4–5.9e-4).
- A broadcasting bug made the first reference-baseline numbers wrong; found from an
  implausible value, fixed with shape-checked metrics (D-0022).
- Pilot limitations: one topology per setting, N = 4, small LR grid, three seeds, budgets
  set from validation-only calibration for wall-time reasons.

## Phase 3 — comparison results (`phase3-comparison-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; config frozen at `743d018`; run restarted from
scratch at `7756a14` after a machine restart (D-0028). Outputs: `artifacts/phase3/`
(`summary.json`, `results_*.json`, `phase3_comparison.png`). 0 failed runs; solver check
max output difference 2e-7 (sequence), 4.6e-5 (static, Neural ODE); largest metric change 6.6e-08. Test metrics, mean ± SD over 3 seeds.

**Trained models** (same budget as Phase 2; Friedman #1 R² ↑, NARMA-10 NRMSE ↓):

| Variant | States | Params (F / N) | Friedman R² | NARMA-10 NRMSE | Mean train time (F / N) |
|---|---|---|---|---|---|
| `birn_n4` (Phase 2 design) | 16 | 101 / 65 | 0.722 ± 0.021 | 0.684 ± 0.015 | 50 / 112 s |
| `birn_n4` with 2× steps | 16 | 101 / 65 | 0.752 ± 0.036 | 0.640 ± 0.036 | 106 / 159 s |
| `birn_n4_disconnected` | 16 | 85 / 53 | **0.842 ± 0.034** | 0.680 ± 0.011 | 46 / 103 s |
| `birn_n1` | 4 | 22 / 14 | 0.712 ± 0.001 | 0.701 ± 0.017 | 21 / 56 s |
| `birn_n8` | 32 | 201 / 133 | 0.800 ± 0.002 | 0.611 ± 0.037 | 116 / 149 s |
| `birn_n4_scale4` | 16 | 101 / 65 | 0.725 ± 0.020 | 0.659 ± 0.013 | 57 / 123 s |
| `mono16` (unstructured CRN) | 16 | 101 / 62 | 0.727 ± 0.016 | 0.644 ± 0.038 | 99 / 149 s |
| `node16` (Neural ODE) | 16 | 737 / 577 | 0.923 ± 0.001 | 0.556 ± 0.044 | 386 / 137 s |
| `mlp` / `gru4` / `gru16` | — | 193 / 81 / 897 | 0.932 ± 0.005 | 0.566 ± 0.010 / 0.331 ± 0.026 | 3 / 2–3 s |
| references | — | — | ridge 0.710; mean −0.007 | ridge 10 lags 0.599; mean 1.003 | — |

**Fixed random kinetics + closed-form ridge readout (reservoir screening):**

| Config | Friedman R² | NARMA-10 NRMSE |
|---|---|---|
| N = 1 / 4 / 8 / 16 / 32 (default topology) | 0.28 / 0.43 / 0.64 / 0.74 / 0.81 | 0.74 / 0.57 / 0.52 / 0.48 / **0.46** |
| N = 8: none / chain / ring / complete transport | 0.64 / 0.63 / 0.64 / **0.45** | 0.53 / 0.52 / 0.52 / **0.78** |
| N = 8: rates k = 1 / [0.01, 100]; 4× input scale | 0.63 / 0.64; 0.64 | 0.51 / 0.53; 0.53 |
| N = 8: linear-only motif | 0.63 | 0.52 |

**Pre-declared readings** (clearly better = difference of means > sum of SDs, n = 3):

| Reading | Friedman #1 | NARMA-10 |
|---|---|---|
| `birn_n4` better than `mono16`, disconnected, N = 1 (H2) | no (disconnected is clearly **better** than connected) | no |
| N = 8 better than N = 4 | **yes** (+0.078) | **yes** (−0.073) |
| 4× input scale better | no (+0.003) | no (−0.024) |
| 2× budget better | not clearly (+0.031 vs margin 0.057) | not clearly (−0.044 vs 0.051) |
| `birn_n4` vs Neural ODE (16 states) | Neural ODE clearly better | Neural ODE clearly better |

### Interpretation

- **H2 (compartmentalization helps) is not supported here.** At equal states and reactions,
  the compartment network is no better than an unstructured monolithic network, and on
  Friedman #1 the *disconnected* compartments are clearly better than the connected ring.
  Consistent with `docs/MATHEMATICS.md` §9: compartments are a prior, and this prior
  (linear coupling of identical motifs) did not match these tasks.
- **Transport mixes and homogenizes.** Complete coupling was the worst topology in both
  reservoir screenings; strong exchange makes compartments similar, so their concentrations
  carry redundant information.
- **Input bottleneck.** With one input species per compartment, an N-compartment network
  receives only N nonnegative combinations of the inputs. On Friedman #1 (10 inputs) the
  fixed-kinetics R² rises monotonically with N, and the linear-motif reservoir with N = 8
  (0.63) is below ridge on the raw inputs (0.71), which is only possible if information is
  lost at the input. More states/inputs (N = 8, 32) helped in every setting.
- **Concentration scale was not the bottleneck.** 4× initial input concentrations changed
  nothing beyond seed noise, in training and in the reservoir. The Phase 2 hypothesis
  (near-linearity at low concentration limits learning) is not supported as stated.
- **Gradient training is the weak link for the temporal task.** A random chemical reservoir
  with a closed-form readout beat every gradient-trained BIRN on NARMA-10 at equal size
  (N = 4: 0.567 vs 0.684) and, at N ≥ 16, beat ridge on lags, GRU-4 and the Neural ODE. The
  readout and kinetics trained jointly by Adam on 80-step windows for 1 200 steps did not
  reach even the optimal readout of the untrained network. On Friedman #1, training did help
  (N = 4: 0.72 trained vs 0.43 fixed), mainly by learning the encoder.
- **Chemistry vs generic dynamics.** A Neural ODE with the same 16 states reached R² 0.92
  and NRMSE 0.56 (with 7–9× more parameters); the mass-action/positivity constraints, not the
  continuous-time formulation, limit BIRN-General on these generic tasks.
- **Cost.** BIRN and Neural ODE training are 7–130× slower than MLP/GRU (21–386 s vs
  2–3 s per run); the reservoir readout costs seconds.

### Limitations of Phase 3

One random structure for `mono16`; three seeds; one budget per model family (the 2× check
only for `birn_n4`); reservoir readouts are closed-form while trained readouts are not, so
"reservoir beats trained" compares training procedures as much as models; only two tasks.

## Phase 3b — quick fixes (`phase3b-quickfix-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; frozen at `d613378` before any test evaluation
(validation-only calibration disclosed). Outputs: `artifacts/phase3b/` (`summary.json`,
`results_*.json`, `phase3b_quickfix.png`). 0 failed runs. Phase 3 rows are reused (same data
and deterministic code). Test metrics, mean ± SD over 3 seeds:

| Variant | Params (F / N) | Friedman R² ↑ | NARMA-10 NRMSE ↓ | Train time (F / N) |
|---|---|---|---|---|
| Phase 3 `birn_n4` (Adam readout) | 101 / 65 | 0.722 ± 0.021 | 0.684 ± 0.015 | 50 / 112 s |
| `n4_adam_allinputs` (input fix only) | 233 / 89 | 0.711 ± 0.001 | 0.661 ± 0.043 | 75 / 112 s |
| `n4_varpro` (training fix only) | 101 / 65 | **0.953 ± 0.001** | **0.498 ± 0.013** | 138 / 113 s |
| `n4_varpro_allinputs` (both) | 233 / 89 | 0.953 ± 0.003 | 0.499 ± 0.004 | 135 / 113 s |
| `n4disc_varpro_allinputs` (no transport) | 217 / 77 | 0.950 ± 0.002 | 0.554 ± 0.014 | 75 / 99 s |
| `n8_varpro_allinputs` | 465 / 181 | **0.953 ± 0.001** | **0.416 ± 0.013** | 248 / 185 s |
| reservoir, all-species inputs, N = 4 / 8 / 32 | — | 0.65 / 0.71 / 0.80 | 0.57 / 0.53 / 0.46 | 5–10 s |
| Phase 3 MLP-16 / Neural ODE-16 | 193 / 737 | 0.932 / 0.923 | — / 0.556 | 3 / 386 s |
| Phase 3 GRU-4 / GRU-16 | 81 / 897 | — | 0.566 / **0.331** | 2–3 s |

Parameter counts of variable-projection models include the readout, which is re-solved in
closed form rather than trained. Friedman #1 has noise variance 1 against a total target
variance of ≈ 24, so R² cannot exceed ≈ 0.96.

**Readings** (pre-declared heuristic): training fix clearly better than Phase 3 on both
tasks (+0.231 R², −0.185 NRMSE); input fix not clearly different with Adam or with
variable projection. Every variable-projection variant is clearly better than the Phase 3
MLP and Neural ODE on Friedman #1; on NARMA-10 the connected N = 4 and N = 8 variants are
clearly better than GRU-4 and the Neural ODE, and no variant reaches GRU-16.

**Solver sensitivity.** With the tight check solver, metrics changed by at most 1.1e-5 (R²)
and 1.5e-4 (NRMSE); individual predictions changed by up to 8e-2 when validation selected a
very small ridge penalty (α = 1e-8), i.e. near-collinear features amplify solver error.
Readouts should keep a minimum α in future protocols.

### Interpretation

- **Phase 3's main weakness was the training procedure, not the chemistry.** Solving the
  linear readout exactly at every step (variable projection, `docs/MATHEMATICS.md` §10) and
  training only the kinetics, transport, flows and encoder by gradient lifted BIRN from
  linear-regression level to near the noise ceiling on Friedman #1 and from worse-than-GRU-4
  to between GRU-4 and GRU-16 on NARMA-10, with the same states and data.
- **The input bottleneck mattered much less than expected** once training was fixed
  (all-species inputs ≈ A-only inputs). Its large effect in the Phase 3 reservoir screening
  came with a random, untrained encoder.
- **Coupling is task dependent.** With proper training, disconnected compartments are as
  good on the static task but clearly worse on NARMA-10 (0.554 vs 0.498): the directed chain
  of CSTRs provides useful memory. Phase 3's "coupling does not help" was confounded by poor
  training.
- **Fairness caveat (important).** The MLP, GRU and Neural ODE baselines were trained in
  Phase 3 with Adam-trained readouts. They were **not** given the closed-form readout, which
  is known to help neural networks too. "BIRN beats MLP/Neural ODE" is therefore not yet an
  equal-procedure comparison; the next experiment must apply variable projection (or an
  equivalent closed-form last layer) to every gradient-trained baseline.
- **Cost.** Variable-projection BIRN takes 75–250 s per run versus 2–3 s for MLP/GRU.

## Phase 3c — fair re-comparison (`phase3c-fair-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; frozen at `27d7177`. Every model trained with
variable projection and evaluated with the same closed-form readout (minimum λ = 1e-5·n).
Outputs: `artifacts/phase3c/`. 0 failed runs; solver check: metric change ≤ 2.7e-6, output
change ≤ 6.3e-4 (the minimum penalty removed the Phase 3b sensitivity). Test metrics, mean
± SD over 3 seeds; parameters include the readout:

| Model | Params | Friedman R² ↑ | Params | NARMA-10 NRMSE ↓ | Train time (F / N) |
|---|---|---|---|---|---|
| BIRN N = 4 | 101 | **0.952 ± 0.002** | 65 | 0.519 ± 0.027 | 138 / 119 s |
| BIRN N = 8, all-species inputs | 465 | **0.953 ± 0.001** | 181 | 0.422 ± 0.007 | 267 / 218 s |
| MLP-16 | 193 | 0.943 ± 0.003 | — | — | 4 s |
| Neural ODE-16 | 737 | 0.950 ± 0.004 | 577 | 0.620 ± 0.409 (0.50 / 0.28 / 1.08) | 39 / 119 s |
| GRU-4 | — | — | 81 | 0.551 ± 0.002 | 6 s |
| GRU-16 | — | — | 897 | **0.036 ± 0.001** | 7 s |

For reference, with Adam-trained readouts (Phase 3): MLP-16 0.932, Neural ODE 0.923 / 0.556,
GRU-4 0.566, GRU-16 0.331, BIRN N4 0.722 / 0.684.

**Verdicts** (difference of means vs sum of SDs): Friedman #1 — both BIRN variants clearly
better than MLP-16 (+0.009 to +0.010), not distinguishable from the Neural ODE. NARMA-10 —
both BIRN variants clearly better than GRU-4 (+0.032, +0.129), clearly worse than GRU-16
(−0.48, −0.39), not distinguishable from the Neural ODE (which was unstable across seeds).

### Interpretation

- **Variable projection helps every model, not only BIRN.** GRU-16 improved from 0.331 to
  0.036 and the Neural ODE on Friedman from 0.923 to 0.950. The Phase 3b statement "BIRN
  beats MLP/Neural ODE" was mostly a training-procedure asymmetry; it is withdrawn.
- **Friedman #1 no longer discriminates.** All models are within 0.01 of each other and of
  the noise ceiling (≈ 0.96). BIRN reaches it with the fewest parameters (101), which is a
  modest, task-specific parameter-efficiency observation, not evidence of a general advantage.
- **On the temporal task BIRN is competitive only at very small size.** It beats a
  parameter-matched GRU (65 vs 81 parameters), but a 16-unit GRU is more than 10× more
  accurate and 30× cheaper to train. Whether BIRN keeps up when *parameter-matched at larger
  sizes* (≈ 180–900 parameters) was not tested.
- **Conclusion for BIRN-General.** With equal training, BIRN is a valid but not a superior
  generic learner on these tasks, at a 20–40× higher training cost. Its case must rest on
  properties generic networks lack — conservation, positivity, interpretable reaction states,
  mechanistic priors — i.e. on BIRN-Physics, as anticipated in the initial assessment.

## Phase 4 — public data audit (2026-12-09)

See `docs/DATA_AUDIT_SAKUU.md`. Key numbers: 23 cells / 4 groups / 11 029 cycles; capacities
3.7 mAh, 0.31 Ah and 0.91 Ah; per-cycle CE robust SD 0.16–0.64 pp vs median inefficiency
≈ 0.15 pp; dominant fluctuation period 22–24 h (or its harmonic) in all cells; 20-cycle
cumulative CE noise ≈ 0.05 pp; summary and time-series files agree exactly.

## Phase 4b — real-data forecasting (`phase4b-sakuu-forecast-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; frozen at `5d201b3` before any held-out evaluation;
hyperparameters fixed a priori. 23 cells, no attrition; 27 folds, 0 failed; BIRN solver check
≤ 1.4e-4 % retention. Outputs: `artifacts/phase4b/`. Macro RMSE over held-out cells
[95 % cell-bootstrap interval]; forecast to cycle 450.

**Capacity retention (% of initial capacity):**

| Model | Cell out, K = 50 | Cell out, K = 100 | Group out, K = 50 | Group out, K = 100 |
|---|---|---|---|---|
| BIRN-Physics | 4.82 [3.34, 6.50] | 5.09 [2.79, 8.50] | 6.30 [4.68, 8.01] | 6.22 [4.18, 9.49] |
| GRU | **3.35** [2.52, 4.24] | **2.88** [2.16, 3.57] | 7.39 [5.74, 9.00] | 7.38 [5.75, 9.06] |
| ridge | 6.12 [4.17, 9.00] | 3.88 [2.55, 5.73] | 15.65 [9.94, 24.64] | 8.85 [7.06, 11.22] |
| training mean | 4.81 [3.93, 5.67] | 4.27 [3.52, 5.00] | **6.07** [4.95, 7.14] | **5.33** [4.46, 6.25] |
| linear extrapolation | 8.05 [6.24, 10.10] | 5.67 [4.45, 6.90] | 8.05 | 5.67 |
| persistence | 7.58 [6.20, 8.97] | 7.24 [5.71, 8.78] | 7.58 | 7.24 |
| BIRN − best baseline | +1.47 [−0.09, +3.25] | +2.21 [−0.04, +5.68] | +0.23 [−1.32, +1.91] | +0.89 [−1.37, +4.38] |

**Smoothed inefficiency (percentage points; measured noise floor ≈ 0.05):**

| Model | Cell out, K = 50 | Cell out, K = 100 | Group out, K = 50 | Group out, K = 100 |
|---|---|---|---|---|
| persistence | **0.121** | **0.128** | **0.121** | **0.128** |
| BIRN-Physics (derived) | 0.124 | 0.147 | 0.128 | 0.150 |
| training mean | 0.132 | 0.142 | 0.152 | 0.161 |
| ridge | 0.145 | 0.142 | 0.190 | 0.184 |
| GRU | 0.148 | 0.164 | 0.246 | 0.250 |
| linear extrapolation | 0.491 | 0.234 | 0.491 | 0.234 |
| BIRN − persistence | +0.003 [−0.008, +0.014] | +0.019 [−0.004, +0.052] | +0.007 [−0.007, +0.021] | +0.022 [−0.004, +0.058] |

Verdict in all eight settings: **not distinguishable** (the interval of the paired difference
includes zero; point estimates favour the baseline every time).

### Interpretation

- **BIRN-Physics did not help on real data.** Within a design the GRU is the best retention
  model (2.9–3.3 %), and BIRN-Physics is close to significantly worse at both K. For an
  unseen design the simple training-mean curve is best and BIRN-Physics is comparable.
  BIRN-Physics is good where fade is smooth (G1: 0.9–1.9 % vs 1.1–1.2 % for the GRU; G3 cell
  out: 3.2–3.8 % vs 4.2–5.4 %) and poor for G2 and G4 (5–10 % vs 2.7–3.6 %), whose curves
  the mechanism with three latent effects cannot follow.
- **Nobody forecasts the knee of an unseen design** (`phase4b_sakuu_forecast.png`, panel c):
  errors of 5–8 % of capacity, comparable to persistence. With 4 designs and no design
  metadata, the knee timing is not learnable from 50–100 early capacity values.
- **Smoothed inefficiency is not forecastable beyond "it stays where it is".** Persistence is
  the best model everywhere at ≈ 0.12–0.13 pp, about 2.5× the noise floor; the residual is
  the end-of-life rise, which no model anticipates.
- **Cost.** BIRN-Physics trains in ≈ 10 s per fold (7 global parameters); the GRU dominated
  the 2 min per fold. Here physics structure is cheap; it is just not more accurate.
- **What this does and does not say.** It is a negative result for *this* mechanism
  (phenomenological fade kinetics without voltage, impedance, temperature or design inputs)
  on *this* dataset (capacity only, 4 designs). It does not test mechanistic models informed
  by richer observables (voltage curves, rest voltages, kMC-derived states).

### Limitations

Hyperparameters were not tuned for any model; GRU with two seeds; 4 design groups;
bootstrap intervals treat cells as independent although group mates are near-replicates;
G2_Cell3 (anomalous cycles) and the right-censored G3 cells were kept; evaluation stops at
cycle 450, before the knee of several cells.

## BIRN-Plant Phase 0–1 (2026-12-10)

Scope executed: audit and exact primitives only (D-0036). Protocol, gates and audit findings:
`docs/PLANT_PROTOCOL.md`. Equations: `docs/MATHEMATICS.md` §11.

| Check | Result |
|---|---|
| Baseline before changes | 115 passed (existing suite, 141 s) |
| After changes | **183 passed** (115 existing + 68 new, 193 s); ruff clean |
| First run of the new tests | 41 passed, 2 failed — both test-design errors, corrected without changing tolerances (D-0036) |
| Exact tank, cascade, batch map vs closed form | within atol 1e-9 / rtol 1e-7 |
| Exact cascade vs tight adaptive solve | within 1e-8 (3.2e-11 on the example line) |
| Routing balances (mixer, splitter, separator) | within 1e-12 |
| Gradients (tank, cascade through `expm`, delay, ridge solve) vs central differences | within rtol 1e-6 / atol 1e-9 |
| Causality (future inputs changed) | past features bitwise identical; input Jacobians lower triangular |
| CPU timing, 32-tank line, 1000 steps, 2 cores | exact forward 0.25–0.37 ms vs 9.3–9.5 ms numerical; gradient 1.7–2.5 ms vs 76–91 ms (seven runs of the example) |

Limits and negative points:

- Nothing was learned or compared with a baseline; the timing concerns one linear unit, not a
  model, and no GRU ratio was measured.
- In signal mode the linear primitives coincide with known models (tapped delay line,
  diagonal state-space model, gamma memory); a linear plant can only tie with those controls.
- The 32-tank line features are numerically rank deficient (condition number ≈ 2e16); with a
  small ridge penalty the training solver's error changes the variable-projection gradient
  by 1.9e-3 relative. The exact update removes that error source, not the ill-conditioning.
- Delay and cascade support regular grids only; no physical-mode delay; no recycle, valve or
  graph object yet.
- The delay gradient is one-sided at integer delays (right-hand derivative).

## BIRN-Plant Phases 2–3 (2026-12-10)

Frozen in commit `26b0508`, run from that clean tree; 225 tests passed before the freeze.
Results, readings and limits: `docs/PLANT_RESULTS.md`. Decision: D-0038.

| Task (test NRMSE) | Candidate `plant_hybrid` | Best plant variant | Strongest control | Verdict |
|---|---|---|---|---|
| Delayed product `u[n] u[n−5]` | 0.0053 ± 0.0019 | `plant_product` 0.0051 ± 0.0029 | `lag_product11` 2.7e-5 | not supported |
| NARMA-10 | 0.148 ± 0.033 | `plant_product` 0.085 ± 0.003 | `gru32` 0.024 ± 0.003 | not supported |

## Ageing physics study (`aging-physics-v1`, 2026-12-11)

Frozen in `a03380a`, run from that clean tree; 259 tests passed before the freeze. Results,
post hoc analyses and limits: `docs/AGING_RESULTS.md`. Decision: D-0040.

| Capacity RMSE (pp), medium noise | 10 cells, in distribution | 100 cells, unseen temperatures | 100 cells, unseen currents |
|---|---|---|---|
| True model (floor) | 0.27 | 0.22 | 0.54 |
| Mechanistic | 0.27 | 0.23 | 0.54 |
| BIRN-Physics | 0.49 | 0.38 | 1.06 |
| PINN | 0.81 | 2.03 | 4.68 |
| Best neural model | 0.60 (Neural ODE) | 1.03 (Neural ODE) | 2.55 (GRU) |

## Open items (next steps, in order)

0. **Carlos:** (a) read the licence on the OSF page / data article and record it in the
   manifest; (b) approve or change the proposed target (D-0031); (c) decide whether the
   synthetic go/no-go (D-0032) should be finished with a revised mechanism.

1. Carlos: push the branches created after 2026-12-10 (`docs/literature-search-2026-12-10`,
   `feat/plant-units`, `feat/plant-phase2-3`, `feat/aging-physics`, `feat/interrogation`) and
   merge the pull request from the latest branch into `main` after the first full CI run.
1b. Carlos: BIRN-Hybrid stopped by its rule (D-0046). Push `feat/interrogation`,
   `feat/criticism`, `feat/hybrid` and `feat/forecast` when convenient.
1c. `forecast-v1`/`forecast-v2` (D-0048, D-0050): hybrid forecasters help with scarce data
   (replicated) and an ensemble of hybrids plus a GRU is the best in-range forecaster; out of
   range nothing helps against fast-charge collapses. Next (Carlos's decision): a porosity or
   resistance state in the compact physics, more informative early measurements, or measured
   cells. Push `feat/forecast` when convenient.
2. Carlos: on `feat/trainable-networks`, `pip install -e ".[dev]"` (adds scikit-learn) and `pytest -q` (95 tests).
3. Literature: open every `Reported` row of `docs/LITERATURE.md` at its DOI, search scholarly
   indices for gamma memory / Laguerre / delay-line reservoirs, read the OSF record licence.
4. Optional, if BIRN-General is pursued: parameter-matched scaling study (BIRN N = 8/16/32
   vs GRU of equal parameter count) on NARMA-10 and a harder memory task.
5. Recommended go/no-go before the CE benchmark: synthetic data from a known
   SEI/inactive-Li reaction mechanism (or authorized kMC); test whether BIRN-Physics beats a
   GRU with few trajectories and under extrapolation, where it should have a structural
   advantage. BIRN-General alone is unlikely to compete with GRU/Neural ODE on generic tasks.
