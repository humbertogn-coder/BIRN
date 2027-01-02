# interrogation-v1 — results (batch design of ageing experiments)

_Run 2026-12-11 from the frozen commit `360f203` (protocol `docs/INTERROGATION_PROTOCOL.md`,
decision D-0041). 4800/4800 campaigns, 0 failed, no duplicates. The cloud environment
restarted once at 3808 rows; the resumable runner continued from the same commit and code.
Evaluation compute 3.3 CPU-hours (two single-threaded workers, about 2 h wall time);
calibration 1200 campaigns (36 min). Outputs (Git-ignored):
`artifacts/interrogation/interrogation-v1/evaluation/` (`results_w*.jsonl`, `summary.json`,
three figures). Outcome decision: D-0042._

## 1. Registered outcomes

| Question | Outcome | Comparisons with an advantage |
|---|---|---|
| **Q1** varied (random) vs constant matrix | **supported only in correctly specified worlds** | 6/22: 4/6 in `known`, 2/16 in mis-specified worlds; 0 reversed |
| **Q2** optimised (D/Ds) vs random | **supported only in correctly specified worlds** | 6/22: 4/6 in `known`, 2/16 in mis-specified worlds; **2 reversed** |
| **Q3** BIRN-Physics vs textbook (extrapolation) | **not supported** | 2/4 (advantage in `partial`, none in `unknown`) |
| **Q4** relaxation vs residual-misfit detection | **not supported** | 2/4 (advantage in `partial`; reversed in `unknown` at 8 cells) |

**Stop rule applies:** Q2 is not supported, so no adaptive (sequential) phase is run.

**Erratum to the frozen protocol text.** §7 of the protocol says that 14 of the 22
comparisons are in mis-specified worlds and requires 7 of them. The frozen analysis code
counts 16 (`p_true`, `ea_err`, `rmse` in `partial` and `unknown`, plus `detect` in both, at
two budgets) and requires 8. 16 is the correct count. Both outcomes are the same under
either reading (2 advantages).

Close call: in Q1, `p_true` in `known` worlds at 2 cells was 0.977 (random) vs 0.883
(constant), +0.094 with a CI excluding zero, just below the 0.10 threshold.

![metrics vs budget](../artifacts/interrogation/interrogation-v1/evaluation/interrogation_metrics_vs_budget.png)

## 2. Correctly specified worlds: design matters as information theory predicts

80 worlds, 20 per hypothesis; means at medium noise.

| Cells | Metric | constant | constant D-opt | random | D-optimal | Ds-optimal |
|---|---|---|---|---|---|---|
| 1 | \|ΔEa\| (kJ/mol) | 9.85 | 8.76 | 5.55 | **2.55** | 7.53 |
| 2 | \|ΔEa\| | 7.86 | 5.89 | 3.83 | **2.46** | 6.62 |
| 4 | \|ΔEa\| | 5.77 | 5.13 | 2.23 | **1.51** | 5.86 |
| 8 | \|ΔEa\| | 3.99 | 3.20 | 1.43 | **1.23** | 3.11 |
| 2 | extrapolation RMSE (pp) | 1.55 | 1.32 | 0.95 | **0.64** | 1.03 |
| 4 | extrapolation RMSE | 1.05 | 0.96 | 0.62 | **0.46** | 0.67 |
| 1 | P(true hypothesis) | 0.66 | 0.52 | 0.84 | 0.82 | **0.95** |
| 2 | P(true hypothesis) | 0.88 | 0.92 | 0.98 | **1.00** | 0.99 |
| 4 | marginal SE of Ea_s (kJ/mol) | 7.8 | 6.9 | 1.8 | **1.3** | 7.0 |

- **One D-optimal cell estimates activation energies better than eight cells of the
  conventional constant matrix** (2.55 vs 3.99 kJ/mol). Cells needed: |ΔEa| ≤ 5 kJ/mol —
  D-optimal 1, random 2, constant 8; extrapolation ≤ 1 pp — D-optimal 2, random 2,
  constant 8; P(true) ≥ 0.9 — Ds-optimal 1, random/D-optimal 2, constant 4.
- Each criterion improves the quantity it targets: D-optimal is best for parameters and
  extrapolation, Ds-optimal is best for identifying which mechanisms exist but is poor for
  activation energies (it spends most cycles at one temperature).
- Most of the gain comes from varying conditions inside a cell (constant → random); the
  optimiser adds a further 25–36 % (random → D-optimal). The expectation stated before
  evaluation (large first step, modest second step) held.
- Uncertainty is honest here: 90 % intervals for Ea_s and Ea_o cover 0.85–0.99 of the
  time.

## 3. Mis-specified worlds: the advantage disappears and confidence becomes misplaced

| Cells | Metric | World | constant | constant D-opt | random | D-optimal | Ds-optimal |
|---|---|---|---|---|---|---|---|
| 4 | \|ΔEa\| (kJ/mol) | partial | 6.85 | 6.60 | 6.74 | 7.97 | 10.56 |
| 4 | \|ΔEa\| | unknown | 5.70 | 5.46 | 5.88 | 5.37 | 15.11 |
| 8 | 90 % coverage of Ea | partial | 0.90 | 0.91 | 0.49 | 0.39 | 0.65 |
| 8 | 90 % coverage of Ea | unknown | 0.93 | 0.94 | 0.33 | 0.28 | 0.34 |
| 4 | extrapolation RMSE (pp) | partial | 1.14 | 1.37 | 1.11 | 1.12 | 1.71 |
| 4 | extrapolation RMSE | unknown | 6.19 | 5.41 | 5.73 | 5.60 | 5.28 |
| 4 | P(true mechanism set) | partial | 0.38 | 0.39 | 0.29 | 0.33 | 0.30 |
| 4 | P(true mechanism set) | unknown | 0.13 | 0.03 | 0.11 | 0.00 | 0.00 |

- **Parameter errors are dominated by bias.** Informative designs shrink the standard
  errors but not the bias, so the intervals cover the truth less often (D-optimal 0.28–0.39
  at 8 cells). The constant matrix keeps nominal coverage only because its intervals are
  wide.
- **Mechanism identification inside a closed family fails.** In `unknown` worlds the
  missing high-temperature lithium loss is attributed to crosstalk: posterior mass on a
  crosstalk hypothesis is 0.85–1.00 for every strategy at 2 or more cells, and 1.00 for
  D- and Ds-optimal from 4 cells. The Ds-optimal design gives the *least* probability to
  the true mechanism set (the 2 reversed comparisons in Q2).
- **More precise data make it worse.** Ds-optimal, 4 cells, low noise, `unknown` worlds:
  all 40 worlds select crosstalk and the SEI activation energy is estimated at a median of
  101 kJ/mol (truth 40; the missing mechanism has 96). Mean |ΔEa| is 55 kJ/mol (38 in
  `partial` worlds).
- **No design compensates for a missing mechanism in extrapolation.** In `unknown` worlds
  the 50 °C target alone has a mean error of about 10 pp for every model.

## 4. Detection of mis-specification

Thresholds were calibrated to 5 % false alarms on calibration worlds. On evaluation
`known` worlds the relaxation test fired in 0–10 % of campaigns (Ds-optimal 7.5–10 %), and
the block misfit test in 1–12.5 %.

| Cells | World | Test | constant | constant D-opt | random | D-optimal | Ds-optimal |
|---|---|---|---|---|---|---|---|
| 4 | partial | relaxation | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | partial | block misfit | 0.15 | 0.43 | 0.28 | 0.55 | 0.65 |
| 4 | unknown | relaxation | 0.10 | 0.48 | 0.30 | 0.38 | 0.65 |
| 4 | unknown | block misfit | 0.13 | 0.08 | 0.25 | 0.58 | 0.58 |
| 8 | unknown | block misfit | 0.15 | 0.05 | 0.43 | 0.68 | 0.78 |

- **Wrong rate laws are found almost always** by the relaxation test (0.92–1.00 from 2
  cells, every strategy). The residual test finds them about half the time.
- **A missing mechanism is found at best two times in three.** Ds-optimal designs detect
  it most often (0.60–0.70 from 2 cells); these are Q2's two advantages in mis-specified worlds. The
  residual test does better than the relaxation test at 8 cells (pooled 0.63 vs 0.43; Q4
  reversed): the two tests are complementary.
- **Caveat (interpretation):** the missing mechanism is activated at high temperature,
  and the information designs spend most cycles at 40 °C for other reasons (oxidation and
  crosstalk are largest there). The detection gain is probably a coincidence of where the
  missing mechanism lives, not a property of the criterion. A missing low-temperature
  mechanism would likely not be found by these designs (not tested).

## 5. BIRN-Physics

| Cells | World | Textbook (BMA) | BIRN-Physics monotone | BIRN-Physics free |
|---|---|---|---|---|
| 4 | known | 0.46 | 0.85 | 1.21 |
| 8 | known | 0.32 | 0.57 | 0.71 |
| 4 | partial | 1.12 | **0.74** | 0.84 |
| 8 | partial | 1.25 | **0.78** | 0.78 |
| 4 | unknown | 5.60 | 5.65 | 6.50 |
| 8 | unknown | 5.21 | 5.10 | 4.49 |

(Extrapolation RMSE in pp, D-optimal designs.)

- **As a predictor:** when the textbook rate laws have the wrong form (`partial`), the
  relaxed network extrapolates better: about 35 % lower error, CI excluding zero, mostly
  at 50 °C and at 1.5C. When a mechanism is missing it does not help (it has no channel
  for that mechanism). When the textbook is right it is worse. This is the first
  favourable result for BIRN-Physics in the project, but it is limited to one kind of
  mis-specification. The registered rule (3 of 4) is not met, so BIRN-Physics is not
  pursued as a predictor in this line.
- **As a detector:** it is useful. Comparing its fit with the best textbook hypothesis
  detects wrong rate laws with few false alarms.
- **Variants:** the `free` variant is unstable with random designs (4 cells: 3.45 pp in
  `known` and 10.3 pp in `unknown`, vs 1.13 and 6.01 for `monotone`). This supports the
  monotone choice made in calibration. 88.6 % of `monotone` fits had all four starts
  converge, against 99.1 % for `free` and 99.7 % for the textbook fits.

![BIRN per target](../artifacts/interrogation/interrogation-v1/evaluation/interrogation_birn_targets.png)

## 6. Noise estimation (fix of the `aging-physics-v1` flaw)

Estimated / true noise had a median of 1.00 at all three levels (capacity 5–95 %:
0.89–1.11; inefficiency 0.90–1.14). With correct models and high noise, D-optimal designs
still gave the best results (4 cells: P(true) 0.95, |ΔEa| 5.5 kJ/mol, 0.81 pp).

## 7. Cost

The designs took 9 s of Fisher-information computation (6561 protocols × 32 prior draws).
One campaign (4 textbook and 2 BIRN fits) took 0.3–11 s depending on the budget.

## 8. Interpretation for the interrogation direction

1. **Experimental design gives a real and large advantage when the model family contains
   the truth.** One information-chosen cell replaces about eight conventional cells for
   activation energies, and two replace eight for extrapolation.
2. **This advantage did not survive mis-specification.** Optimised designs then produce
   precise, confident and wrong answers. Bayesian model comparison within a closed family
   misattributes a missing mechanism to an existing one. The limiting factor is model
   adequacy, not the design algorithm.
3. **What worked under mis-specification was criticism:** relaxing the rate laws (BIRN
   relaxation test) and checking residuals.

Possible next steps (a new pre-registered experiment; not run):

- design for model criticism: choose experiments that maximise the discrepancy between the
  textbook and relaxed models, or detection power over a family of plausible missing
  mechanisms, both cold and hot;
- an open hypothesis family with a "none of the above" option (the relaxed network and
  generic extra-loss terms as hypotheses);
- richer observables (voltage curves, dV/dQ), since capacity and coulombic efficiency
  alone confound mechanisms;
- an adaptive phase only after these.

## 9. Limitations

- Synthetic worlds. In `known` worlds the model prior equals the world prior (best case).
  Mis-specification is represented by one choice of altered rate laws and one hot missing
  mechanism.
- Short campaigns: 200 cycles, 4 segments, 9 levels, at most 8 cells. One random design
  per world.
- In 11 % of `monotone` BIRN fits at least one start stopped at the 600-step limit. It is part of
  the calibrated procedure.
- The protocol text miscounted the mis-specified comparisons (erratum in §1). The outcome
  is unaffected.
