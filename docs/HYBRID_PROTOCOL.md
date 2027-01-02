# hybrid-v1 — protocol (BIRN-Hybrid, first execution)

_Frozen 2026-12-14, after calibration on separate data and before any evaluation run.
Configuration `configs/hybrid/hybrid_v1.json`; frozen selection (learning rates and chosen
models) `configs/hybrid/hybrid_v1_selection.json`; code `src/birn/hybrid/`,
`benchmarks/hybrid/`; tests `tests/test_hybrid.py`. Decision record D-0045._

## 1. Question

**Can chemical reaction-inspired layers improve the accuracy, parameter efficiency, data
efficiency or generalization of conventional neural networks?** (Carlos, 2026-12-14.) The
answer is not assumed to be positive. This first execution covers variants A (chemical
activations), B (chemical interactions) and C (residual chemical blocks) on synthetic
problems (groups 1 and 2), and decides whether real data (group 3), the adaptive layer (D)
and recurrent hybrids (E, group 4) are justified.

## 2. What the audit of the repository changed

- **Original BIRN is not re-run.** The ODE-solved static reactor network was already
  compared on Friedman #1 (phase 3, `docs/STATUS.md`): test R² 0.72–0.84 against 0.93 for
  an MLP, with 17–40 times the training time. Those numbers are the "BIRN original"
  reference; re-running them would repeat an experiment without new justification.
- **Residual BIRN uses the closed-form layers.** `BIRN(h)` in `h + λ·BIRN(h)` is a block
  Dense → chemical map → Dense, not an ODE solve (spec: prioritise analytic solutions).
- **Prior evidence against H5.** BIRN-Plant (D-0038) found that explicit products explained
  the gain of kinetic interaction units in temporal tasks and did better. H5 is tested again
  here because the setting (static feed-forward layers, equilibrium and catalytic forms) is
  different, but the prior expectation is negative.
- **Reused:** the second-order closed form (`birn.plant.units.second_order_batch`, here
  extended to signed inputs), the vectorised JAX training style, the pre-registration
  workflow. No new dependencies.

## 3. Mathematical formulation (details: `docs/MATHEMATICS.md` §14)

**A. Chemical activations.** Exact solutions of mass-action kinetics at a fixed
dimensionless time, written `f(c) = c·h(c)` for concentration `c ≥ 0`:

| Model | Kinetics | `f(c)` | Equivalent known function |
|---|---|---|---|
| `chem_first` | A → P | `c e^{−k}` | linear (sanity control) |
| `chem2` | 2A → P | `c / (1 + α c)` | Michaelis–Menten form; odd extension = trainable softsign |
| `chem_order` | nA → P, n ∈ (1.1, 4) | `c (1 + (n−1) α c^{n−1})^{−1/(n−1)}` | n = 2 softsign, n = 3 ISRU |
| `chem_inhib` | substrate inhibition | `c / (1 + a c + b c²)` | rational (1, 2) |
| `chem_auto` | A + B → 2B (fuel a) | `c (a + c) / (c + a e^{−(a+c)τ})` | logistic growth |
| `chem_comp` | A → P1 vs 2A → P2 | `ln(1 + u g c) / u` | symmetric logarithm |
| `chem_mix` | per-unit softmax mixture of second order, inhibition, autocatalytic, competitive | | mixture of activations |

**Signed inputs.** Default: odd extension `x·h(|x|)` (no information loss, no singularity;
slope at 0 is `h(0)`). Ablations: `chem2_softplus` (`c = softplus(x)`, output ≥ 0) and
`chem2_split` (two species `relu(±x)` with separate α). All parameters are per unit,
positive through `softplus(raw) + 1e-4`.

**B. Chemical interactions.** Block `h → [c, P]` with `c = softplus(h)` and one feature per
sparse pair `(i, i+1 mod W)`; each pair reacts in its own compartment:

| Model | `P(a, b)` | Limits / equivalence |
|---|---|---|
| `int_kinetic` | A + B ⇌ P after unit time (exact Riccati solution, `kf`, `kr`) | `kf → 0`: `kf·a·b`; fast irreversible: `min(a, b)`; long time: equilibrium |
| `int_equilibrium` | A + B ⇌ P at equilibrium (K) | smooth minimum |
| `int_catalytic` | A + E → P + E | gate `a (1 − e^{−k e})` |
| `int_competitive` | Michaelis–Menten with competing substrate | divisive normalisation |

**C. Residual block.** `h_out = h + λ·Dense(g(Dense(h)))`, λ trainable, initialised at 0
(λ receives a gradient at 0; tested). `res_chem`: g = second-order activation; `res_int`:
g = kinetic interaction; control `res_conv`: g = GELU.

## 4. Controls (baselines)

Architecture of the activation family: Dense(W) → act → Dense(W) → act → Dense(1).

| Set | Models |
|---|---|
| Activation baselines (`base_A`) | ReLU, Tanh, GELU, SiLU, Softplus, softsign (α fixed at 1), safe Padé rational (3, 2) (PAU-style, initialised to leaky ReLU), cubic polynomial (initialised to GELU), per-unit mixture of Tanh/GELU/SiLU/Softplus (`mix_conv`) |
| Interaction baselines (`base_B`) | same block with `P` = trainable product (`int_product`), smooth minimum (`int_softmin`), both (`int_both`), product of raw pre-activations (`int_poly`); and the low-rank multiplicative/bilinear layer `mult` = (U h) ⊙ (V h) |
| Residual baseline | `res_conv` |
| Chemical sets | `chem_A` = 8 activations above (not `chem_first`); `chem_B` = 4 interactions; `chem_all` = chem_A + chem_B + residual chemical blocks |

**Exact equivalences checked numerically (`tests/test_hybrid.py`):** second order odd =
softsign/trainable softsign; Michaelis–Menten = scaled second order; general order n = 2 and
n = 3 = softsign and ISRU; inhibition = rational (1, 2); competitive = scaled symmetric
logarithm; first-order network = affine map; kinetic interaction → product (slow), → min
(fast irreversible), → equilibrium (long time); catalytic = gate; competitive binding =
divisive normalisation. None of these is presented as a chemistry-specific advantage.

## 5. Problems

| Group | Problem | Inputs | OOD (extrapolation) | Favourable form |
|---|---|---|---|---|
| 1 | `xor` | 2 | x1 ∈ [1, 1.5] | |
| 1 | `friedman` (#1) | 10 | x1 ∈ [0.8, 1] | |
| 1 | `rational` | 2 | x1 ∈ [2, 3] | yes |
| 1 | `exponential` | 2 | x1 ∈ [2, 2.5] | |
| 1 | `interactions` (x1x2 + 2x3x4x5 + x6) | 6 | x1 ∈ [1, 1.5] | |
| 1 | `nonchemical` (sin, abs, cos) | 2 | x1 ∈ [1.5, 2.25] | |
| 2 | `arrhenius` | T, Ea | T ∈ [340, 370] K | |
| 2 | `langmuir` (competitive adsorption) | 4 | p_A ∈ [5, 10] | yes |
| 2 | `mm_inhibition` | 3 | S ∈ [10, 20] | yes |
| 2 | `diffusion` (erfc, Arrhenius D) | 3 | t ∈ [2, 3] | |
| 2 | `coupled` (A → B → C) | 3 | t ∈ [4, 6] | |
| 2 | `degradation` (SEI + plating capacity) | 3 | cycles ∈ [500, 800] | |
| 2 | `butler_volmer` | 4 | η ∈ [0.1, 0.15] V | |

"Favourable" problems have the algebraic form of a library map; conclusions require wins
outside them. Most group-2 problems use exponentials, erfc or sinh, which are not in the
library.

## 6. Data and training

- Pools per problem: train 2000, validation 500, ID test 2000, OOD test 2000 (noise-free
  targets). Calibration uses a separate pool (different data seed) without test sets.
- Inputs and targets standardised with training-pool statistics. Training/validation noise:
  Gaussian, 5 % of the target SD (nominal) or 20 % (high).
- Seven data slots per seed: training fractions 1, 5, 10, 25, 50, 100 % (20–2000 samples) at
  nominal noise, and 100 % at high noise. Subsets are nested; validation size
  `max(20, min(500, n/4))`.
- Adam, gradients clipped at global norm 10, batch 64 with replacement, 4000 steps; the
  checkpoint with the lowest validation MSE (every 100 steps) is kept. All runs of a model
  and problem are vectorised.
- **Parameter budgets:** M ≈ 1200 and S ≈ 300 total parameters (every activation, reaction,
  mixture, residual and output parameter counted); the width of each model is the one whose
  count is closest to the budget (within 10 %). Equal optimisation budget: same steps, batch
  and learning-rate grid for every model.
- **Metric:** test NMSE = MSE / variance of the ID test targets (also for OOD).

## 7. Calibration and selection (separate data, 3 seeds)

Every model at budget M, 100 % data, nominal noise, seeds 0–2, learning rates {1e-3, 3e-3,
1e-2, 3e-2} on the calibration pool (grid extension: §10). Frozen from validation only:

1. the learning rate of each (model, problem): lowest median validation error;
2. for each problem, the model chosen from each comparison set (`chem_A`, `base_A`,
   `chem_B`, `base_B`, `chem_all`, `base_all`): lowest median validation error at its
   learning rate.

Evaluation: seeds 10–14 on the evaluation pool, every model at budget M and all 7 slots;
the chosen models of `chem_A`, `base_A`, `chem_all` and `base_all` also at budget S.

## 8. Hypotheses and pre-registered criteria (`benchmarks/hybrid/hybrid_summary.py`)

**Per-problem comparison of a chemical model A with a baseline B** (5 paired seeds): A is
*better* if the ratio of geometric-mean NMSE is ≤ 0.90 (≥ 10 % lower error, the
specification's preliminary threshold) **and** A is better in ≥ 4 of 5 seeds; *worse*
symmetrically (ratio ≥ 1/0.90 and worse in ≥ 4 seeds). Non-finite NMSE counts as 1000.

| Hypothesis | Comparison | Supported if |
|---|---|---|
| **H1** nonlinear representation | chosen `chem_A` vs chosen `base_A`, 13 problems, 100 % data, ID test, budget M | better in ≥ 4 problems, ≥ 2 of them non-favourable, and more wins than losses |
| **H2** parameter efficiency | chosen `chem_all` at S vs chosen `base_all` at M; reference: the same baseline at S | number of problems with `chem_S / base_M ≤ 1.10` exceeds the number with `base_S / base_M ≤ 1.10` by ≥ 3 |
| **H3** data efficiency | chosen `chem_A` vs `base_A`, group 2 (7 problems) × fractions 1, 5, 10 % = 21 cells | better in ≥ 7 cells, ≥ 2 non-favourable, more wins than losses |
| **H4** extrapolation | as H1 on the OOD test | as H1 |
| **H5** chemical interactions | chosen `chem_B` vs chosen `base_B`, 13 problems | better in ≥ 4, more wins than losses |
| **H6** computational efficiency | width 32, 4 inputs, idle machine: training step and inference time | ≥ 4 of the 6 chemical activations (chem2, order, inhib, auto, comp, mix) within 1.25× GELU for both, and `int_kinetic` within 1.5× `int_product` for both |
| **H7** specialisation | `chem_mix` per-unit mixture weights, 100 % data | the same dominant kinetics in ≥ 4/5 seeds with mean weight ≥ 0.4 in ≥ 8 problems, and ≥ 3 different dominant kinetics across those problems (the same statistic is reported for `mix_conv`) |

**Residual (variant C).** `res_chem` vs `res_conv` with the same rule (advantage if better
in ≥ 4 problems and more wins than losses). The branch is "used" if the median over problems
of the median relative contribution `‖λ·BIRN(h)‖ / ‖h‖` is ≥ 0.1.

**Descriptive (no decision):** ablations (trainable α vs softsign, chemistry vs rational,
signed extensions, kinetic vs its product and min limits, chemical vs conventional
mixtures, residual chemical vs conventional), high-noise slot, gradient statistics
(non-finite gradients, fraction clipped), convergence (step of the best checkpoint),
learned orders and α, per-problem NMSE tables, overall `chem_all` vs `base_all`.

**Continuation rule (first execution).**
- Group 3 (real data): only if H1, H3, H4 or H5 is supported, or the residual block has an
  advantage.
- Variant E and group 4 (recurrent, temporal): only if H1 or H5 is supported.
- Variant D (input-dependent mixture): only if H7 is supported **and** one of H1/H3/H4 is.
- Otherwise development of more complex BIRN-Hybrid architectures stops (specification §10).

## 9. Compute budget

4 CPU-hours for calibration, evaluation and cost measurement (2 cores, single-threaded
workers). Cost (H6) is measured with no other job running.

## 10. Calibration results

Calibration used only the calibration pool (different data seed, no test sets): 780 jobs
(30 models × 13 problems × 2 passes), 0 failures, about 58 min on two single-threaded
workers (the cloud environment restarted once during the second pass; the resumable runner
continued from the same code).

- **Learning-rate grid extended before freezing.** With the initial grid {1e-3, 3e-3, 1e-2}
  the upper edge 1e-2 was chosen in 245 of 390 (model, problem) pairs, so 3e-2 was added
  for every model (the same lesson as `aging-physics-v1`). Final choices: 1e-3 in 29, 3e-3 in
  109, 1e-2 in 179, 3e-2 in 73 pairs.
- **Differences on validation are small.** Median over problems of validation error
  relative to GELU: interaction blocks 0.95–0.96 (chemical and controls alike), `mix_conv`
  0.96, rational 0.97, `chem2_softplus` 0.98, chem2 1.02, `chem_mix` 1.04, ReLU 1.13,
  `chem_auto` 1.49, `chem_first` 68 (linear network, as expected).
- **Cost (H6) was measured at this point**, on the idle machine before evaluation
  (`artifacts/hybrid/hybrid-v1/cost.json`); the H6 thresholds above were written before
  the measurement and are not changed.
- **Frozen choices per problem** (`configs/hybrid/hybrid_v1_selection.json`):

| Problem | chem_A | base_A | chem_B | base_B | chem_all | base_all |
|---|---|---|---|---|---|---|
| `xor` | chem_mix | mix_conv | int_competitive | int_softmin | chem_mix | mix_conv |
| `friedman` | chem_mix | poly | int_kinetic | mult | res_int | poly |
| `rational` | chem_order | mix_conv | int_equilibrium | int_product | int_equilibrium | int_product |
| `exponential` | chem_inhib | poly | int_catalytic | int_softmin | chem_inhib | poly |
| `interactions` | chem2_softplus | poly | int_competitive | int_poly | int_competitive | poly |
| `nonchemical` | chem_inhib | mix_conv | int_competitive | int_softmin | chem_inhib | mix_conv |
| `arrhenius` | chem2_softplus | poly | int_kinetic | int_product | chem2_softplus | poly |
| `langmuir` | chem2_softplus | mix_conv | int_equilibrium | int_both | chem2_softplus | int_both |
| `mm_inhibition` | chem_mix | softsign | int_kinetic | int_both | chem_mix | softsign |
| `diffusion` | chem2_softplus | mix_conv | int_equilibrium | int_softmin | int_equilibrium | int_softmin |
| `coupled` | chem2_softplus | mix_conv | int_equilibrium | int_both | int_equilibrium | int_both |
| `degradation` | chem2_softplus | poly | int_kinetic | int_product | chem2_softplus | poly |
| `butler_volmer` | chem2_split | poly | int_catalytic | int_softmin | int_catalytic | poly |


## 11. Limitations known before evaluation

- Synthetic problems only; widths ≈ 10–40 units; one optimiser and one step budget; three
  learning rates. Models that need longer training or other optimisers are not explored.
- Selection by validation on a separate calibration pool with 3 seeds can pick a suboptimal
  model per set; the same procedure applies to chemical and baseline sets.
- 13 problems and 5 seeds: per-problem decisions are coarse.
- "Favourable" is a judgement on the algebraic form, fixed before evaluation.
