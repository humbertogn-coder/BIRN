# criticism-v1 — results (model criticism on PyBaMM virtual batteries)

_Run 2026-12-12 from the frozen commits `b57d755` (designs) and `fc5bcbc` (thresholds and
rules); decisions D-0043 and D-0044. Ground truth: 564 PyBaMM DFN simulations (144 for
calibration, 420 for evaluation), all complete, about 5.1 CPU-hours; 810 evaluation campaigns
fitted, 0 failed, 0.45 CPU-hours. Outputs (Git-ignored):
`artifacts/criticism/criticism-v1/` (cells, results, `summary.json`, two figures)._

## 1. Registered outcomes

| Question | Outcome | Comparisons with an advantage |
|---|---|---|
| **Q1** criticism design vs conventional (detection) | **not supported** | 1/6 (cracking, 1 cell); 4 ties at 100 % |
| **Q2** criticism design vs D-optimal (detection) | **not supported** | 0/6; all ties at 100 % |
| **Q3** voltage diagnostics vs design | **no clear difference** | design better in 2/6 (cracking, 1-2 cells), never worse |
| **Q4** relaxed model extrapolates better | **not supported** | 0/4; consistently 8-18 % lower error, below the 20 % threshold |

**Stop rule applies:** criticism-oriented batch design is not pursued further in this form.

**The experiment hit a ceiling.** Both missing mechanisms were strong enough that any design
with more than one temperature per cell detected them in every world from a single cell. A
difference between designs could only appear for the conventional design. This limits what
Q1 and Q2 could show: they test detection rates, not signal strength.

![detection](../artifacts/criticism/criticism-v1/evaluation/criticism_detection.png)

## 2. Detection of a missing mechanism

Library test, capacity and coulombic-efficiency data. Detection rate per world is averaged
over 3 noise replicates, then over 10 worlds per type.

| World | Design | 1 cell | 2 cells | 4 cells |
|---|---|---|---|---|
| plating | all three | 1.00 | 1.00 | 1.00 |
| cracking | conventional | 0.43 | 0.87 | 1.00 |
| cracking | D-optimal | 1.00 | 1.00 | 1.00 |
| cracking | criticism | 1.00 | 1.00 | 1.00 |
| sei (false alarms) | conventional | 0.00 | 0.07 | 0.23 |
| sei (false alarms) | D-optimal | 0.00 | 0.00 | 0.07 |
| sei (false alarms) | criticism | 0.07 | 0.17 | 0.13 |

- **Varying the temperature within a cell is what matters.** The two designs that vary
  temperature within each cell detect cracking with one cell. The conventional matrix
  (one constant condition per cell) needs two to four cells. This is the same lesson as
  `interrogation-v1`, now on PyBaMM batteries we did not write ourselves.
- **Signal strength (descriptive, not registered).** The criticism design amplified the
  cracking signal: median library statistic with one cell was 99 for criticism, 36 for
  D-optimal and 3 for conventional. That difference would matter for weaker missing
  mechanisms; here both designs were far above their thresholds.
- **False alarms were not well controlled.** Thresholds were calibrated to 5 % on 8 SEI
  calibration worlds per design. On the 10 evaluation SEI worlds the rates were 0–23 %.
  The criticism design (17 % at 2 cells) and the conventional design (23 % at 4 cells)
  exceeded the 10 % limit. With only a few calibration worlds, the thresholds themselves
  are uncertain. Any real application needs many more in-family reference cells.
- **Other tests.** The relaxation test gave the same picture (conventional: 0.67, 0.83 and
  1.00 for cracking). The residual block-misfit test was much weaker: conventional 0.07,
  0.07, 0.50; criticism 1.00.

## 3. Voltage-curve diagnostics (Q3)

Degradation-mode estimates were fitted from the C/20 reference curves with the electrode
potentials. They added nothing to detection: the library test gave the same rates with and
without them. At this noise level their scatter (LAM_NE sd 0.26 % of capacity) is about as
large as the active-material loss in the cracking worlds. For cracking with 1 and 2 cells,
the criticism design with capacity data alone beat the conventional design with
diagnostics (1.00 vs 0.47 and 0.83). Designing helped more than measuring more here, but
this falls short of the registered threshold (4 of 6 comparisons).

## 4. Localisation

Fraction of campaigns in which each extension fitted best (basic observables, all designs
and budgets):

| World | E5 cold loss | E3 resistance | E1 cycle-accelerating | E2 hot | E0 constant |
|---|---|---|---|---|---|
| plating | 49 % | 32 % | 10 % | 8 % | 1 % |
| cracking | 85 % | 2 % | 5 % | 3 % | 5 % |
| sei (no missing mechanism) | 10 % | 57 % | 12 % | 14 % | 7 % |

The generic library says *where* the textbook fails, in the sense of conditions: both
missing mechanisms showed up mainly as extra lithium loss when cold. It does not say
*which* mechanism. Plating and cracking were attributed to the same term, so capacity and
coulombic-efficiency data do not separate them here. Without a missing mechanism, the best
term is mostly the resistance term fitting noise.

## 5. Extrapolation (Q4)

Mean RMSE over the two held-out conditions (5 °C/0.65C and 45 °C/0.3C, 150 cycles), in
percent of nominal capacity, 4 cells:

| World | Design | textbook | relaxed | textbook + best extension |
|---|---|---|---|---|
| sei | criticism | 1.24 | 1.23 | 1.23 |
| plating | conventional | 4.35 | 3.04 | 4.29 |
| plating | D-optimal | 4.94 | 5.75 | 4.98 |
| plating | criticism | 3.93 | 3.62 | 3.58 |
| cracking | conventional | 1.05 | 0.90 | 0.90 |
| cracking | D-optimal | 0.94 | 0.94 | 0.80 |
| cracking | criticism | 0.93 | 0.78 | 0.79 |

- The relaxed network lowered the error in most cases (8–18 % with the criticism design),
  but never by the registered 20 %. With the D-optimal design in plating worlds it was
  worse.
- **No model extrapolates plating worlds well:** errors of 3–6 % of capacity for every model
  and design.
- In SEI worlds even the correct model family has 1.2 % error at these targets. The
  reduced model misses capacity effects at 5 and 45 °C that PyBaMM has, for example
  resistance growth.

![extrapolation](../artifacts/criticism/criticism-v1/evaluation/criticism_extrapolation.png)

## 6. Other checks

- Estimated / true noise: median 1.01 for both capacity and inefficiency (5–95 %:
  0.82–1.21).
- All three starts converged in 94 % of fits.
- Capacity lost after 100 cycles (conventional cells, RPT): SEI 0.35 % (0.13–0.83),
  plating 4.3 % (2.1–11.9), cracking 1.2 % (0.8–2.3).

## 7. Interpretation

1. **Supported here:** detecting that a simple ageing model is incomplete is cheap if each
   cell sees more than one temperature. One such cell sufficed in every PyBaMM world with
   a missing mechanism; constant-condition cells needed up to four.
2. **Not supported:** a design built specifically for criticism did better than a
   parameter-optimal design. Both were at the ceiling, though the criticism design gave a
   roughly three times stronger signal.
3. **Not supported:** voltage-curve diagnostics at realistic noise helped detection.
4. **Main open problem: telling missing mechanisms apart.** Capacity and efficiency data
   say "there is extra lithium loss when cold" but not whether it is plating or cracking.
5. **Practical warning:** false-alarm control needs many reference cells known to be
   in-family.

## 8. Limitations

- One cell chemistry and parameter set (LG M50/OKane2022), one textbook family, two
  missing-mechanism types with large effects (ceiling).
- 10 worlds per type and 8 null calibration worlds: confidence intervals and thresholds are
  coarse.
- Development choices (fast dead-lithium plating, SEI-only textbook model, extension E5,
  per-design thresholds) were made on development and calibration worlds and are recorded
  in D-0043. They were not made on evaluation worlds.
- Measurement noise was assumed: 2.5 mAh, 10 ppm inefficiency, 1 mV.

**Possible next step (not run):** a dose-response experiment that scales the strength of
the missing mechanisms down. It would find where designs actually differ in detection, and
in how many cells. It could include observables that can separate plating from cracking:
voltage relaxation after charge for plating, and impedance.
