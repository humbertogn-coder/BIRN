# interrogation-v1 — protocol (batch design of ageing experiments)

_Frozen 2026-12-11, before any evaluation world was simulated. Configuration:
`configs/interrogation/interrogation_v1.json`; frozen designs
`configs/interrogation/interrogation_v1_designs.json`; frozen calibration
`configs/interrogation/interrogation_v1_calibration.json`. Code: `src/birn/interrogation/`,
`benchmarks/interrogation/`. Decision record: `docs/DECISIONS.md` D-0041._

## 1. Question

After `aging-physics-v1` (D-0040), Carlos proposed (2026-12-11) a new direction, provisionally
called *Electrochemical Interrogation AI* (`interrogation` in the repository): not only
predicting degradation better, but **identifying electrochemical mechanisms by choosing which
experiments to run**. Virtual batteries with known, partially known and unknown mechanisms are
interrogated with three kinds of protocol — constant temperature and current, randomly varied,
and selected by information criteria — and the results are compared on rate-constant
recovery, identifiability, uncertainty, detection of unknown mechanisms, extrapolation and the
number of cells needed. Start simple and decide whether a scientific advantage exists before
adding complexity.

This experiment is **Phase 1: batch (non-adaptive) design**. All cells of a campaign are
planned before any data are seen. A sequential (adaptive) phase is run only if Q2 below is
supported (stop rule, §7).

**Prior art (not verified in this session; no web access).** Optimal experimental design for
model discrimination (Box–Hill, Atkinson's T- and Ds-optimality), Bayesian optimal design and
closed-loop battery protocol optimisation (e.g. Attia et al., Nature 2020) are established
fields. This study makes no novelty claim; it tests whether these ideas give a measurable
advantage in this setting, with the BIRN models as one of the tools.

## 2. Virtual batteries (`birn.interrogation.generators`, NumPy, independent of the models)

Units and bookkeeping as in `aging-physics-v1` (`docs/AGING_PROTOCOL.md` §2): states cyclable
lithium `Q`, SEI lithium `s` (`S0 = 0.005`), dead lithium `D`, oxidizable electrolyte `E`;
one cycle = charge `1/I_c` h + discharge `1/I_d` h + rest 1 h; observations per cycle are
discharge capacity and coulombic inefficiency `eps = (lithium loss + q_ox) / (Q + q_ox)`.
Arrhenius factor `A(T, Ea) = exp(-Ea/R (1/T - 1/298.15 K))`.

A **world** is one battery type (global constants and rate laws). A **campaign** runs `B`
cells of that world; each cell has its own log-normal multipliers (sd 0.2) on the three base
rate constants, fixed per world and cell index so that every strategy meets the same cells.

| World kind | Mechanisms and rate laws | Candidate models contain the truth? |
|---|---|---|
| `known` (4 types, one per hypothesis) | SEI `ds/dt = c_s / s` (parabolic); plating `dD = k_p A I_c^alpha (s/0.05) Q` **on/off**; oxidation `q = k_o A E / I_c`, `E' = max(E − gamma q, 0)`; crosstalk **on/off**: a fraction `phi` of the oxidation charge consumes cyclable lithium | yes (exactly; tested to 1e-12) |
| `partial` | plating on, no crosstalk, but different laws: SEI with mixed reaction/diffusion control `ds/dt = c_s / (s + delta)`, `delta` 0.02–0.04; plating with a soft current threshold `softplus((I_c − I_th)/0.1)` normalised at 1C, `I_th` 0.5–0.7C; oxidation second order in `E` | no (every candidate mis-specified) |
| `unknown` | `known`-base plus a lithium loss no candidate contains: `k_x A(T, Ea_x) dt`, `k_x` ≈ 5e-6 /h (log-normal sd 0.3), `Ea_x` 90–110 kJ/mol (negligible at 25 °C, large when hot) | no (missing mechanism) |

**World prior** (also the prior of the candidate models; Gaussian with the same mean and
standard deviation where the world prior is uniform):

| Parameter | Distribution |
|---|---|
| `k_s` | log-normal, median 1.2e-6 /h, sd(log) 0.5 |
| `Ea_s` | uniform 20–60 kJ/mol |
| `k_p` | log-normal, median 1e-4, sd(log) 0.5 |
| `Ea_p` | uniform −70 to −20 kJ/mol |
| `alpha` | uniform 1–3 |
| `k_o` | log-normal, median 6.5e-5 /h, sd(log) 0.5 |
| `Ea_o` | uniform 40–80 kJ/mol |
| `gamma` | log-uniform 3–15 |
| `phi` | uniform 0.3–0.8 (logit stored) |

**Noise:** independent Gaussian, medium `σ_Q = 0.003`, `σ_eps = 1e-4` (primary); low
(0.001, 1e-5) and high (0.01, 1e-3) for robustness only. Noise is drawn per world, strategy,
noise level and cell index, so budgets are nested.

## 3. Experiments

Each cell runs **200 cycles in 4 segments of 50 cycles**. In each segment the temperature and
charge rate take one of 9 levels: T ∈ {10, 25, 40} °C × I_c ∈ {0.3, 0.65, 1.0} C; discharge
at 0.75C. A protocol is a sequence of 4 levels (6561 possible). Budgets `B ∈ {1, 2, 4, 8}`
cells. Extrapolation targets (never used for fitting or design): a typical cell (multipliers
1) for **600 cycles** at constant 0 °C/0.65C, 50 °C/0.65C, 25 °C/1.5C and 10 °C/1.0C.

## 4. Strategies (`birn.interrogation.design`)

| Strategy | Protocols |
|---|---|
| `constant` | conventional matrix, one constant level per cell, nested: 25/0.65, 40/0.65, 10/0.65, 25/1.0, 40/1.0, 25/0.3, 10/1.0, 40/0.3 (°C/C) |
| `constant_d` | D-optimal design restricted to constant protocols |
| `random` | uniformly random level sequences, drawn per world (nested) |
| `d_optimal` | pseudo-Bayesian D-optimal: greedily maximises the average over 32 prior draws of `log det(P0 + Σ_c M_c)`; `M_c` = marginal Fisher information of cell `c` about the 9 global parameters of the encompassing model (plating and crosstalk on), after eliminating that cell's latent multipliers (Schur complement with their prior); `P0` = prior precision; nominal (medium) noise |
| `ds_optimal` | same, Ds-optimal for the discrimination parameters `(log k_p, logit phi)` — information about whether plating and crosstalk exist |

Designs depend only on the prior and were computed once (`run.py designs`) and frozen. Their
prior-averaged criteria (higher = more information) were, before any campaign:

| Budget | `constant` D / Ds | `constant_d` | `random` (mean of 200 draws) | `d_optimal` | `ds_optimal` |
|---|---|---|---|---|---|
| 1 | 20.6 / 3.42 | 27.8 / 5.71 | 27.3 / 4.32 | 32.0 / 4.71 | 28.5 / 6.68 |
| 2 | 26.6 / 5.07 | 31.2 / 6.29 | 32.8 / 5.53 | 38.4 / 6.57 | 33.6 / 7.73 |
| 4 | 30.1 / 5.92 | 35.5 / 7.73 | 39.1 / 6.92 | 44.9 / 7.92 | 39.1 / 9.00 |
| 8 | 38.2 / 8.26 | 40.7 / 8.76 | 45.4 / 8.32 | 51.1 / 9.56 | 45.9 / 10.38 |

The D-optimal design favours 40 °C at 0.3C (oxidation and crosstalk are largest per cycle at
low current and high temperature) combined with 10 °C at 1C (plating); the Ds-optimal design
spends most cycles at 40 °C/0.3C and ends with a high-current segment.

**Expectation stated before evaluation:** a large gain from constant to varied protocols
(≈ 9 nats of D-criterion at B = 4), a modest gain from random to optimised (≈ 6 nats, about
30 % smaller geometric-mean standard errors), and optimised designs possibly fragile under
mis-specification because they rely on the assumed model.

## 5. Inference (`birn.interrogation.inference`)

**Noise is estimated from each campaign's data** (fixes the fixed-scale flaw of
`aging-physics-v1`): robust (MAD) scale of second differences pooled over cells, divided by
√6, separately for capacity and inefficiency. The likelihood is Gaussian with these scales.

**Textbook family:** the four nested hypotheses of §2 (plating on/off × crosstalk on/off).
Global parameters have the Gaussian prior of §2; per-cell log multipliers have prior
N(0, 0.3²) (deliberately broader than the truth, 0.2). MAP by Levenberg–Marquardt
(`optimistix`, all terms written as residuals), 4 starts (prior mean + 3 prior draws), ≤ 400
steps. **Laplace evidence** with the Gauss–Newton precision gives posterior hypothesis
probabilities (equal prior odds). Parameters and their marginal standard errors (latents
integrated) come from the maximum-posterior hypothesis; extrapolation uses the
posterior-weighted average (BMA) of the hypotheses' MAP predictions.

**BIRN-Physics (relaxed):** the generalized-mass-action network of `aging-physics-v1`
driven cycle by cycle, with priors centred on the textbook kinetic orders (sd 0.5 in order
space) and the textbook priors on rate constants and activation energies; no crosstalk
channel. Two variants: `free` (orders in (−3, 3), as in `aging-physics-v1`) and `monotone`
(orders in the reactant amounts `Q` and `E` restricted to [0, 3): a rate cannot grow as its
reactants are depleted). The primary variant is chosen on calibration worlds (§8). 4 starts,
≤ 600 steps.

**Mis-specification tests (detection):**
- *relaxation test* (primary): `Δ = min_h cost_h − cost_BIRN` — how much better the relaxed
  network fits than the best textbook hypothesis (costs = negative log posterior);
- *block misfit test* (secondary): standardised residuals of the maximum-posterior hypothesis
  averaged in blocks of 10 cycles, `T = (Σ b² − n_b)/sqrt(2 n_b)`.
Each fires above its threshold, calibrated per budget to a 5 % false-alarm rate on
calibration `known` worlds (all strategies pooled).

## 6. Metrics (per campaign)

| Metric | Definition |
|---|---|
| `p_true` | posterior probability of the true hypothesis (`known`) or of the true mechanism set, plating without crosstalk (`partial`, `unknown`) |
| `ea_err` | mean of `|ΔEa_s|` and `|ΔEa_o|` (kJ/mol), maximum-posterior hypothesis |
| `ea_cover` | fraction of `Ea_s`, `Ea_o` inside the 90 % Laplace interval |
| `rmse` | BMA extrapolation RMSE over the 4 targets × 600 cycles (capacity, percentage points) |
| `detect` | relaxation test fires (`known`: false alarm; `partial`/`unknown`: detection) |
| secondary | `log k` errors, marginal standard errors, per-target RMSE, block-misfit detection, posterior mass on crosstalk, BIRN extrapolation, run time |

**Worlds:** evaluation — 20 per known hypothesis (80), 40 `partial`, 40 `unknown`
(seeds 2026121200 + i); calibration — 10 per hypothesis, 10 `partial`, 10 `unknown` (seeds
99100 + i), never used for evaluation. All 5 strategies × 4 budgets at medium noise; low and
high noise at B = 4 (textbook only).

## 7. Pre-registered decision rules (`benchmarks/interrogation/interrogation_summary.py`)

**Advantage of strategy A over B** (paired over worlds; 10,000 bootstrap resamples of the
mean paired difference, seed 2026121199): for `ea_err` and `rmse`, A's mean ≥ 20 % lower and
the 95 % CI of the difference excludes 0; for `p_true` and `detect`, A's mean ≥ 0.10 higher
and the CI excludes 0. A detection advantage also requires A's false-alarm rate on evaluation
`known` worlds at that budget ≤ 0.10.

**Comparisons** at the decision budgets **B = 2 and 4**: `p_true`, `ea_err`, `rmse` in
`known`, `partial`, `unknown`; `detect` in `partial`, `unknown` — 11 × 2 = **22**, of which
14 in mis-specified worlds and 6 in `known` worlds.
_(Erratum added 2026-12-11 after evaluation: the correct count is 16 mis-specified
comparisons, and the frozen analysis code requires 8 of 16; see
`docs/INTERROGATION_RESULTS.md` §1. Outcomes are the same under either reading.)_

- **Q1 (varied vs constant):** A = `random`, B = `constant`.
- **Q2 (optimised vs random):** A = `ds_optimal` for `p_true` and `detect`, `d_optimal` for
  `ea_err` and `rmse`; B = `random`.

Outcome for Q1 and Q2: **supported** if A has the advantage in ≥ 15 of 22 comparisons and in
≥ 7 of the 14 mis-specified ones; **supported only in correctly specified worlds** if not, but
A has the advantage in ≥ 4 of the 6 `known` comparisons; otherwise **not supported**. The
number of reversed comparisons (B's advantage) is reported.

- **Q3 (BIRN-Physics as a predictor):** primary BIRN variant vs the textbook BMA, `rmse`, in
  `partial` and `unknown` worlds, `d_optimal`, B = 4 and 8 (4 comparisons). Supported if
  BIRN has the advantage in ≥ 3. If not, BIRN-Physics is not pursued as a predictor in
  this line.
- **Q4 (BIRN-Physics as a detector):** relaxation test vs block misfit test, detection rate
  in `partial` and `unknown`, pooled over `random`, `d_optimal`, `ds_optimal`, B = 4 and 8
  (4 comparisons, paired by campaign). Supported if the relaxation test has the advantage in
  ≥ 3.

**Stop rule:** if Q2 is not supported, no adaptive phase; the next step would be redesigning
observables or the hypothesis family, not more optimisation.

**Cells needed (descriptive):** for each strategy and world kind, the smallest budget at
which mean `p_true` ≥ 0.9, mean `ea_err` ≤ 5 kJ/mol, mean `rmse` ≤ 1 pp, detection ≥ 0.8.

## 8. Calibration and what was seen before freezing

**During development (seeds 3, 5, 11, 21 — neither calibration nor evaluation):** the
textbook family and BIRN-Physics reproduce the generator (1e-16; monotone BIRN within 1e-5 of
the textbook base model); fits converged from every start; in single examples, the textbook
family attributed mis-specification to crosstalk (posterior ≈ 1 on a crosstalk hypothesis
in `partial` and `unknown` worlds), the block misfit statistic stayed near zero in
mis-specified worlds, the relaxed BIRN-Physics fitted mis-specified worlds markedly better
than the best textbook hypothesis, and the `free` BIRN variant diverged at 50 °C in one
`partial` world (negative order in the electrolyte). These observations motivated the
relaxation test as the primary detector and the `monotone` variant.

**Calibration (1200 campaigns on the 60 calibration worlds, all strategies and budgets,
medium noise; `interrogation_calibrate.py`; 0 failures; ≈ 36 min on two single-threaded
workers).** The decision rules of §7 were written before the calibration finished and were
not changed afterwards. The calibration fixed:

| Budget | relaxation threshold (`monotone`) | (`free`) | block misfit threshold |
|---|---|---|---|
| 1 | 3.41 | 3.67 | 1.76 |
| 2 | 3.76 | 3.92 | 1.81 |
| 4 | 4.12 | 4.58 | 1.25 |
| 8 | 4.14 | 4.52 | 1.11 |

(95th percentiles over 200 `known` campaigns per budget.)

- **Primary BIRN variant: `monotone`**, by the rule stated before calibration (lower mean
  extrapolation RMSE over calibration `partial` + `unknown` worlds, all strategies, B = 4
  and 8): `monotone` 3.42 pp, `free` 3.84 pp (n = 200). Seen at the same time: the textbook
  BMA had 3.14 pp on the same campaigns. Q3 was not changed.
- Convergence: all 4 textbook starts converged in 99.8 % of 4800 fits; the best and worst
  start differed by > 1 cost unit in 0.25 %. All 4 BIRN starts converged in 85.4 %
  (`monotone`; the others stopped at the 600-step limit) and 99.3 % (`free`). The step limit
  is part of the procedure: calibration and evaluation use the same limit, so the relaxation
  thresholds are calibrated for it.
- Noise estimated from data / true noise: capacity median 1.005 (5–95 %: 0.90–1.12),
  inefficiency 1.015 (0.91–1.13).
- Mean time per campaign (4 textbook + 2 BIRN fits): 0.6, 1.5, 2.9, 9.2 s for B = 1, 2, 4, 8.


## 9. Limitations known before evaluation

- In `known` worlds the model prior equals the world prior: the best case for Bayesian
  inference and model-based design. Mis-specification is represented only by the specific
  `partial` and `unknown` choices.
- Batch designs are computed for the encompassing model at nominal noise; they are not
  re-optimised for each world (that is the adaptive phase).
- Observables are only capacity and coulombic inefficiency per cycle (no impedance, no
  voltage curves), and cells are short (200 cycles).
- `random` uses one random design per world; its spread across worlds is part of its error.

## 10. Reproduction

```
python benchmarks/interrogation/run.py designs configs/interrogation/interrogation_v1.json
python benchmarks/interrogation/run.py run configs/interrogation/interrogation_v1.json --phase calibration --worker 0 --workers 2 --single-thread   # and worker 1
python benchmarks/interrogation/interrogation_calibrate.py configs/interrogation/interrogation_v1.json
python benchmarks/interrogation/run.py run configs/interrogation/interrogation_v1.json --phase evaluation --worker 0 --workers 2 --single-thread    # and worker 1
python benchmarks/interrogation/interrogation_summary.py configs/interrogation/interrogation_v1.json
```
