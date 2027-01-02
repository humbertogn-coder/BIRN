# BIRN-Plant results — Phases 2 and 3

_2026-12-10. Protocol and frozen definitions: `docs/PLANT_PROTOCOL.md` §6–7; configurations
`configs/plant/*.json`; script `benchmarks/plant/run.py`. Both experiments were frozen in
commit `26b0508` and run from that clean tree. Tables below are generated from
`artifacts/plant/*/summary.json`. New data seeds: no number here is comparable digit for
digit with the legacy sequences of earlier phases._

## Outcome in one paragraph

**The pre-registered decision rule is not met on either task: the extension is not supported
and the broad claim is dropped** (`docs/DECISIONS.md` D-0038). On the delayed-product task a
plain regression on lag products is exact and the hybrid plant model is level with GRU-16.
On NARMA-10 the hybrid model (0.148) is far behind GRU-32 (0.024) and GRU-16 (0.035).
Interaction units do help a plant model a great deal (0.386 without them), and the best plant
variant reaches 0.085 with 48 trained nonlinear parameters — but that variant uses explicit
products, not reaction kinetics. The reaction units are no better than their closed-form
weak-reaction limit and cost 12–18 times more to train. No run failed in either experiment.

## 1. `plant-phase2-memory-v1` — calibration of memory operators

472 rows (280 final runs, 192 learning-rate selection runs), 0 failed or non-finite;
1771 s of wall time on 2 cores (budget 3600 s). Bold = plant units with learned parameters.

**Recall at six lags — mean test NRMSE (mean ± SD, 3 seeds; no SD = deterministic model)**

| Model | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|
| tapped delay line, lags 0..K−1 | 0.667 | 0.500 | 0.334 | 0.000 |
| delay taps, evenly spread, fixed | 0.992 | 0.931 | 0.424 | 0.000 |
| **delay taps, learned** | 0.394 ± 0.100 | 0.228 ± 0.093 | 0.003 ± 0.000 | 0.000 ± 0.000 |
| tank bank, log-spaced, fixed | 0.917 | 0.791 | 0.765 | 0.760 |
| tank bank, random, fixed | 0.923 ± 0.009 | 0.839 ± 0.051 | 0.791 ± 0.019 | 0.769 ± 0.009 |
| **tank bank, learned** | 0.807 ± 0.001 | 0.756 ± 0.020 | 0.726 ± 0.000 | 0.718 ± 0.001 |
| diagonal linear state-space, learned | 0.806 ± 0.000 | 0.758 ± 0.023 | 0.724 ± 0.001 | 0.719 ± 0.000 |
| tanks in series, fixed | 0.800 | 0.700 | 0.654 | 0.622 |
| **tanks in series, total time learned** | 0.801 ± 0.000 | 0.686 ± 0.000 | 0.581 ± 0.000 | 0.475 ± 0.000 |
| **tanks in series, every stage learned** | 0.801 ± 0.000 | 0.660 ± 0.001 | 0.554 ± 0.001 | 0.452 ± 0.000 |
| discrete gamma memory, μ = 0.5 | 0.799 | 0.653 | 0.531 | 0.518 |
| discrete gamma memory, learned | 0.793 ± 0.002 | 0.534 ± 0.001 | 0.336 ± 0.000 | 0.002 ± 0.000 |
| dense linear state-space, learned | 0.692 ± 0.005 | 0.518 ± 0.003 | 0.339 ± 0.006 | 0.001 ± 0.000 |
| echo state network, fixed | 0.826 ± 0.037 | 0.740 ± 0.028 | 0.637 ± 0.025 | 0.548 ± 0.021 |
| GRU, learned | 0.771 ± 0.066 | 0.517 ± 0.004 | 0.340 ± 0.014 | 0.004 ± 0.001 |

**NARMA-10 — test NRMSE**

| Model | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|
| tapped delay line, lags 0..K−1 | 0.817 | 0.808 | 0.416 | 0.384 |
| delay taps, evenly spread, fixed | 0.983 | 0.736 | 0.757 | 0.384 |
| **delay taps, learned** | 0.788 ± 0.094 | 0.534 ± 0.123 | 0.389 ± 0.001 | 0.384 ± 0.000 |
| tank bank, log-spaced, fixed | 0.664 | 0.597 | 0.582 | 0.579 |
| tank bank, random, fixed | 0.636 ± 0.011 | 0.595 ± 0.007 | 0.589 ± 0.006 | 0.580 ± 0.001 |
| **tank bank, learned** | 0.606 ± 0.000 | 0.586 ± 0.001 | 0.583 ± 0.000 | 0.578 ± 0.001 |
| diagonal linear state-space, learned | 0.630 ± 0.041 | 0.601 ± 0.007 | 0.585 ± 0.001 | 0.581 ± 0.001 |
| tanks in series, fixed | 0.798 | 0.547 | 0.504 | 0.496 |
| **tanks in series, total time learned** | 0.582 ± 0.000 | 0.549 ± 0.000 | 0.500 ± 0.000 | 0.459 ± 0.002 |
| **tanks in series, every stage learned** | 0.582 ± 0.000 | 0.547 ± 0.000 | 0.490 ± 0.000 | 0.444 ± 0.000 |
| discrete gamma memory, μ = 0.5 | 0.778 | 0.553 | 0.482 | 0.479 |
| discrete gamma memory, learned | 0.597 ± 0.000 | 0.525 ± 0.000 | 0.384 ± 0.000 | 0.384 ± 0.000 |
| dense linear state-space, learned | 0.672 ± 0.131 | 0.552 ± 0.145 | 0.384 ± 0.000 | 0.384 ± 0.001 |
| echo state network, fixed | 0.795 ± 0.022 | 0.823 ± 0.010 | 0.769 ± 0.038 | 0.608 ± 0.082 |
| GRU, learned | 0.514 ± 0.001 | 0.330 ± 0.005 | 0.034 ± 0.003 | 0.025 ± 0.001 |

**Recall by lag (test NRMSE per lag, mean over seeds)**

| Model | lag 1 | lag 3 | lag 5 | lag 10 | lag 20 | lag 30 | summed r² |
|---|---|---|---|---|---|---|---|
| tapped delay line, K = 8 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.002 | 3.01 |
| delay taps learned, K = 8 | 0.001 | 1.001 | 0.006 | 0.003 | 0.002 | 0.354 | 4.67 |
| GRU, K = 8 | 0.026 | 0.091 | 0.146 | 0.839 | 0.999 | 1.002 | 3.27 |
| gamma memory learned, K = 16 | 0.000 | 0.000 | 0.000 | 0.152 | 0.863 | 1.003 | 4.23 |
| GRU, K = 16 | 0.011 | 0.031 | 0.041 | 0.099 | 0.893 | 0.963 | 4.26 |
| tank bank learned, K = 32 | 0.027 | 0.607 | 0.830 | 0.913 | 0.956 | 0.976 | 2.25 |
| tanks in series fixed, K = 32 | 0.043 | 0.438 | 0.681 | 0.795 | 0.868 | 0.909 | 3.14 |
| tanks in series, stages learned, K = 32 | 0.001 | 0.017 | 0.152 | 0.716 | 0.887 | 0.940 | 3.79 |
| echo state network, K = 32 | 0.037 | 0.118 | 0.248 | 0.877 | 1.001 | 1.006 | 3.15 |
| gamma memory learned, K = 32 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 | 6.00 |
| GRU, K = 32 | 0.002 | 0.002 | 0.002 | 0.003 | 0.006 | 0.010 | 6.00 |

**Training wall time relative to the GRU with the same K (recall / NARMA-10)**

| Model | K = 4 | K = 8 | K = 16 | K = 32 |
|---|---|---|---|---|
| delay taps, learned | 0.84 / 0.79 | 0.86 / 0.71 | 0.80 / 0.65 | 0.67 / 0.59 |
| tank bank, learned | 0.82 / 0.75 | 0.86 / 0.69 | 0.74 / 0.65 | 0.69 / 0.60 |
| tanks in series, total time learned | 1.68 / 1.50 | 1.76 / 1.57 | 1.61 / 1.50 | 1.40 / 1.32 |
| tanks in series, every stage learned | 1.61 / 1.55 | 1.74 / 1.50 | 1.62 / 1.45 | 1.40 / 1.34 |
| discrete gamma memory, learned | 0.94 / 0.95 | 0.93 / 0.85 | 0.90 / 0.80 | 0.74 / 0.76 |
| dense linear state-space, learned | 0.94 / 0.81 | 0.92 / 0.77 | 0.82 / 0.72 | 0.72 / 0.68 |

### Readings (as listed in the configuration)

1. **Learning delays and time constants helps, by very different amounts.** Learned delay
   taps are clearly better than fixed evenly spread taps at every K (recall, K = 8: 0.23 vs
   0.93). Learning the tank time constants gains little (0.756 vs 0.791). Learning the total
   residence time of tanks in series gains a moderate amount at K ≥ 8 (K = 32: 0.475 vs
   0.622), learning every stage slightly more (0.452).
2. **Which kernel serves which lag.** A tank bank resolves only lag 1; tanks in series resolve
   lags up to about 5 with 32 stages and lose longer lags to dispersion; delay taps resolve
   exactly the lags they land on. With K = 8, learned taps recover four or five of the six
   lags exactly; which ones depends on the seed (K = 4: 0.39 ± 0.10; K = 8: 0.23 ± 0.09).
3. **Plant units against the models they coincide with.**
   - Tank bank vs diagonal state-space model: the same within 0.003 on recall and 0.024 on
     NARMA-10, as expected for one model class under two parameterisations.
   - Learned delay taps are the best model at equal number of *features read out* on recall,
     clearly better than the GRU at every K. This is not a memory advantage: the taps read
     from a buffer of 32 stored samples at every K, and a tapped delay line with the same 32
     samples is exact. The result says that a few taps can be placed on the right samples by
     gradient descent, not that less needs to be stored.
   - **Tanks in series lose to the discrete gamma memory** at every K ≥ 8 on recall (K = 32:
     0.452 vs 0.002) and on NARMA-10 (0.444 vs 0.384). The learned gamma memory moves to
     μ = 0.995 at K = 32, i.e. it becomes the tapped delay line; a finite cascade of
     continuous mixed tanks cannot, and its 32 features have numerical rank 17–22. This is
     the counterexample that hypothesis H1 of the specification names.
4. **Generic recurrent models.** GRU, dense linear state-space model, gamma memory and tapped
   delay line reach nearly the same recall error at each K (0.50–0.53 at K = 8, 0.33–0.34 at
   K = 16):
   recall of independent inputs is limited by the number of states, not by the model. On
   NARMA-10 the GRU is far ahead from K = 8 on (0.034 at K = 16); every linear operator stops
   at the linear limit 0.384.
5. **Cost.** Closed-form plant units train in 0.6–0.9 times the GRU's time at equal K; tanks
   in series, with one matrix exponential per evaluation, in 1.3–1.8 times. The engineering
   target (at most 5 times the GRU) is met for every unit.

Some "clear" differences under the n = 3 criterion are practically irrelevant (for example
tank bank vs diagonal state-space model, 0.807 vs 0.806).

## 2. `plant-phase3-hybrid-v1` — primary outcome

136 rows, 0 failed or non-finite; 3615 s of wall time on 2 cores (budget 6300 s). Learning
rate selected with model seed 0; five confirmatory seeds 10–14. Counts are features read
out / latent dynamic states / stored-history samples; the readout adds 33 parameters (78 for
`lag_product11`, 17 for the 16-feature models).

**Delayed product — test NRMSE, five confirmatory seeds**

| Model | Mean ± SD | Min – max | Features / states / buffer | Trained nonlinear parameters | Training time (s) | Learning rate |
|---|---|---|---|---|---|---|
| lag_product11 (77 features) | 2.7e-05 | — | 77 / 0 / 11 | 0 | 0.0 | — |
| delay_mlp (12 lags, MLP-32) | 0.0019 ± 0.0005 | 0.0015 – 0.0025 | 32 / 0 / 12 | 416 | 4.5 | 0.1 |
| gru32 | 0.0024 ± 0.0003 | 0.0020 – 0.0028 | 32 / 32 / 0 | 3329 | 6.8 | 0.03 |
| gru16 | 0.0049 ± 0.0007 | 0.0040 – 0.0060 | 16 / 16 / 0 | 897 | 5.5 | 0.1 |
| plant_product (explicit product units) | 0.0051 ± 0.0029 | 0.0000 – 0.0070 | 32 / 20 / 32 | 48 | 7.3 | 0.1 |
| **plant_hybrid** (candidate: reaction units) | 0.0053 ± 0.0019 | 0.0023 – 0.0071 | 32 / 36 / 32 | 64 | 131.7 | 0.1 |
| plant_weak (ablation: closed-form weak reaction) | 0.0084 ± 0.0062 | 0.0031 – 0.0176 | 32 / 36 / 32 | 48 | 8.0 | 0.1 |
| esn32 | 0.3228 ± 0.0591 | 0.2313 – 0.3892 | 32 / 32 / 0 | 0 | 0.0 | — |
| tapped_delay32 | 0.3725 | — | 32 / 0 / 32 | 0 | 0.0 | — |
| plant_linear (no interaction units) | 0.3726 ± 0.0002 | 0.3723 – 0.3729 | 32 / 20 / 32 | 25 | 9.5 | 0.01 |
| birn_n4 (original BIRN) | 0.5638 ± 0.0283 | 0.5187 – 0.5925 | 16 / 16 / 0 | 65 | 94.3 | 0.1 |

Decision rule: strongest control `lag_product11` (2.66e-05); candidate 0.00525; error ratio 197.1; candidate better in 0 of 5 seeds; training-time ratio not applicable (control has no training) → **not supported**.

**NARMA-10 — test NRMSE, five confirmatory seeds**

| Model | Mean ± SD | Min – max | Features / states / buffer | Trained nonlinear parameters | Training time (s) | Learning rate |
|---|---|---|---|---|---|---|
| gru32 | 0.0241 ± 0.0026 | 0.0225 – 0.0287 | 32 / 32 / 0 | 3329 | 6.9 | 0.03 |
| gru16 | 0.0345 ± 0.0015 | 0.0331 – 0.0368 | 16 / 16 / 0 | 897 | 5.3 | 0.03 |
| plant_product (explicit product units) | 0.0846 ± 0.0029 | 0.0809 – 0.0869 | 32 / 20 / 32 | 48 | 7.4 | 0.1 |
| plant_weak (ablation: closed-form weak reaction) | 0.1423 ± 0.0307 | 0.1163 – 0.1935 | 32 / 36 / 32 | 48 | 8.8 | 0.03 |
| **plant_hybrid** (candidate: reaction units) | 0.1482 ± 0.0325 | 0.1267 – 0.2058 | 32 / 36 / 32 | 64 | 106.9 | 0.03 |
| delay_mlp (12 lags, MLP-32) | 0.3033 ± 0.0013 | 0.3016 – 0.3049 | 32 / 0 / 12 | 416 | 4.2 | 0.01 |
| lag_product11 (77 features) | 0.3682 | — | 77 / 0 / 11 | 0 | 0.0 | — |
| tapped_delay32 | 0.3838 | — | 32 / 0 / 32 | 0 | 0.0 | — |
| plant_linear (no interaction units) | 0.3855 ± 0.0006 | 0.3848 – 0.3863 | 32 / 20 / 32 | 25 | 9.4 | 0.03 |
| birn_n4 (original BIRN) | 0.5023 ± 0.0163 | 0.4872 – 0.5258 | 16 / 16 / 0 | 65 | 88.9 | 0.1 |
| esn32 | 0.5594 ± 0.0881 | 0.4566 – 0.6961 | 32 / 32 / 0 | 0 | 0.0 | — |

Decision rule: strongest control `gru32` (0.0241); candidate 0.148; error ratio 6.2; candidate better in 0 of 5 seeds; training-time ratio 15.6 → **not supported**.

**Overall: not supported (neither task).**

### What the controls and ablations show

- **Interaction units matter; chemistry does not.** Without interaction units the plant model
  sits at the linear limit (0.386 on NARMA-10). With them it reaches 0.148 (reaction units),
  0.142 (their closed-form weak-reaction limit) or 0.085 (explicit product of two learned
  taps, filtered by a tank). The kinetic units are not distinguishable from their
  weak-reaction limit and are clearly worse than explicit products on NARMA-10; on the
  delayed product the three are within seed spread of each other. Finite-rate kinetics,
  depletion and the reverse reaction bought nothing here. This is the counterexample named
  for hypothesis H2.
- **Cost.** The kinetic units need the adaptive solver: 107–132 s per training run against
  7–9 s for the closed-form variants and 5–7 s for the GRUs (12–18 and 15–24 times more),
  and 15–25 times more per forward pass. The tight-solver check changed their outputs by
  at most 3.2e-6.
- **Against generic models.** On NARMA-10 GRU-16 is 2.5 times and GRU-32 3.5 times better than
  the best plant variant. On the delayed product the plant variants are level with GRU-16 and
  two to three times worse than delay + MLP and GRU-32; ridge regression on lag products is
  exact because it contains the target.
- **Against earlier reactor models.** The original BIRN (0.50 on NARMA-10, 0.56 on the delayed
  product) is the worst trained model on both tasks. The explicit-product plant is about six
  times better on NARMA-10 and trains 12 times faster.
- **Interpretability (descriptive).** The units recover the lags of the generating equation.
  Delayed product: a unit with delays (0, 5) within ±0.2 in 15 of 15 runs. NARMA-10: a unit
  with delays (0, 9) — the term `u[t−9] u[t]` — in 5 of 5 runs of the explicit-product
  variant, 4 of 5 of the weak-reaction variant and 2 of 5 of the kinetic variant.
- **Optimisation is fragile.** Finding a pair of delays depends on the learning rate: on the
  delayed product the kinetic and explicit-product models stayed at the linear level (0.35,
  0.37) for learning rates 0.01 and 0.03 and only 0.1 worked; the weak-reaction model worked
  at all three. Seed spread is large for the kinetic model on NARMA-10 (0.127–0.206).

### Exploratory observation (post hoc, not part of the registered analysis)

At a matched *parameter* count the explicit-product plant is far ahead of the GRU on
NARMA-10: 48 nonlinear + 33 readout parameters give 0.085, while the GRU with 4 hidden units
(81 + 5 parameters, Phase 2, seeds 0–2, same sequence) gives 0.514 and with 8 units
(257 + 9) gives 0.330. At matched *stored state* the comparison reverses: the plant keeps 20
states and a 32-sample buffer, and GRU-32 with 32 states gives 0.024. The plant model is
parameter-efficient, not state-efficient, and it was built with the product structure of
this task family in mind. It would need a new, pre-registered experiment on tasks without
that structure before anything is claimed.

## 3. Limits

- Two synthetic task families, one sequence each, inputs i.i.d. uniform; three seeds in
  Phase 2, five in Phase 3; one training budget (1200 steps) and one small learning-rate grid.
- `plant_product`, the strongest plant variant, was registered as a control; the candidate
  was the kinetic model. The registered verdict concerns the candidate.
- The solver check of the original BIRN changed single predictions by up to 3.3e-3 on the
  delayed product (1.0e-4 on NARMA-10); its mean errors are far from every other model, so
  this does not affect a reading.
- Calibration values seen before the freeze are listed in D-0037.

## 4. Figures and files

`artifacts/plant/plant-phase2-memory-v1/plant-phase2-memory-v1.png`,
`artifacts/plant/plant-phase3-hybrid-v1/plant-phase3-hybrid-v1.png` (Git-ignored, regenerate
with `--part summary`), per-run rows in `results_<task>.json`, manifests with environment and
configuration next to them.
