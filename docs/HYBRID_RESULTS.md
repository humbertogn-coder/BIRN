# hybrid-v1 — results (BIRN-Hybrid, first execution)

_Run 2026-12-14 from the frozen commit `8388bff` (protocol `docs/HYBRID_PROTOCOL.md`,
decision D-0045; outcome D-0046). Calibration: 780 jobs, 0 failed, 1.74 CPU-hours.
Evaluation: 426 jobs (30 models × 13 problems at budget M, plus 36 chosen models at budget S;
35 vectorised runs each), 0 failed, 1.53 CPU-hours. Cost measurement before evaluation.
Total about 3.4 CPU-hours (budget 4). Outputs (Git-ignored): `artifacts/hybrid/hybrid-v1/`._

## 1. Registered outcomes

| Hypothesis | Outcome | Count (chemical better / worse) |
|---|---|---|
| **H1** nonlinear representation (ID, 100 % data) | **not supported** | 3 / 8 of 13 problems |
| **H2** parameter efficiency | **not supported** | non-inferior at ¼ of the parameters: chemical 3, baseline 3 problems |
| **H3** data efficiency (group 2, 1–10 % data) | **not supported** | 5 / 8 of 21 cells; 0 wins outside the favourable problems |
| **H4** extrapolation (OOD) | **not supported** | 3 / 8 of 13 |
| **H5** chemical interactions vs product, min, bilinear, polynomial | **not supported** | 1 / 4 of 13 |
| **H6** cost within 1.25× GELU (1.5× product for interactions) | **not supported** | 2 of 6 activations within the limit; kinetic interaction 1.68× the product to train |
| **H7** specialisation of the chemical mixture | **not supported** | consistent in 4 of 13 problems, 1 dominant kinetics (inhibition) |
| Residual block (variant C), `res_chem` vs `res_conv` | **no advantage** | 0 / 10 of 13; the branch is used (median relative contribution 0.38) |

**Continuation rule:** real data no, recurrent/temporal no, variant D no. **Development of
more complex BIRN-Hybrid architectures stops** (specification §10).

The plain reading: chemical layers are not better than the best conventional, rational,
polynomial or multiplicative alternative chosen in the same way. They are worse more often
than better, and they cost the same or more.

![per-problem ratios](../artifacts/hybrid/hybrid-v1/hybrid_ratios.png)

## 2. Activations (H1, H3, H4)

Chosen chemical activation vs chosen baseline (both selected on calibration validation),
NMSE ratio (< 1: chemical better):

| Problem | Chemical | Baseline | ID 100 % | OOD |
|---|---|---|---|---|
| xor | chem_mix | mix_conv | **0.68** | 1.28 |
| friedman | chem_mix | poly | 2.20 | 3.00 |
| rational * | chem_order | mix_conv | 1.17 | 2.33 |
| exponential | chem_inhib | poly | 1.12 | 65 |
| interactions | chem2_softplus | poly | 5.50 | 7.0 |
| nonchemical | chem_inhib | mix_conv | **0.59** | **0.80** |
| arrhenius | chem2_softplus | poly | 1.00 | 7.3 |
| langmuir * | chem2_softplus | mix_conv | **0.72** | **0.63** |
| mm_inhibition * | chem_mix | softsign | 1.11 | 11 |
| diffusion | chem2_softplus | mix_conv | 1.12 | 1.15 |
| coupled | chem2_softplus | mix_conv | 1.26 | 0.84 |
| degradation | chem2_softplus | poly | 1.29 | **0.064** |
| butler_volmer | chem2_split | poly | 1.93 | 5.1 |

(* favourable algebraic form.)

- **The strongest baselines were not the standard activations.** The cubic polynomial
  activation and the conventional mixture were chosen in 12 of 13 problems. Bounded
  chemical activations lose clearly where the target grows or has many products
  (interactions, Friedman, exponential and Arrhenius OOD, Butler–Volmer).
- **The OOD wins are about extrapolation of the baseline, not chemistry.** In `degradation`
  the cubic polynomial extrapolates badly (OOD NMSE 0.88). The conventional mixture
  (0.056), ReLU (0.077) and SiLU (0.12) also do better than it, as well as `chem2_softplus`
  (0.056). Saturating activations extrapolate well when the target saturates and badly when
  it grows (exponential, ×65).
- **Data efficiency.** The only wins at 1–10 % data are in the two favourable problems
  (`langmuir`, `mm_inhibition`). In `butler_volmer` the chemical activation is 1.6–8.9 times
  worse.

![data efficiency](../artifacts/hybrid/hybrid-v1/hybrid_data_efficiency.png)

## 3. Interactions (H5)

The chosen chemical interaction was better than the chosen control in 1 problem
(`degradation`, 0.78) and worse in 4 (Friedman 1.67, exponential 1.18, interactions 1.18,
coupled 1.30). Ablations (wins/losses over 13 problems, kinetic layer first):

| Comparison | Wins / losses | Median ratio |
|---|---|---|
| kinetic A + B ⇌ P vs trainable product | 6 / 2 | 0.88 |
| kinetic vs smooth minimum | 0 / 3 | 0.98 |
| kinetic vs product + smooth minimum | 2 / 3 | 0.98 |
| equilibrium vs smooth minimum | 0 / 3 | 1.04 |
| kinetic vs low-rank multiplicative layer `mult` | 10 / 1 | 0.49 |

The kinetic layer beats its own slow-reaction limit (the product) but not its
fast-reaction limit (the smooth minimum), and not the two together. Its gain comes from the
min-like saturation, which an explicit smooth minimum gives at lower cost. This matches
BIRN-Plant (D-0038): what helps can be written down without chemistry. The low-rank
multiplicative layer was the weakest interaction control here, so beating it is not
evidence for chemistry.

## 4. Residual block (variant C)

`res_chem` was worse than the same block with GELU in 10 of 13 problems (median ratio 1.34)
and better in none. The network did not ignore the chemical branch. λ moved away from 0
(median |λ| 0.04–0.59) and the branch contributed 10–77 % of the norm of `h` (median 0.38,
against 0.25 for the GELU branch). It used the branch and got worse results. `res_int`
(kinetic interaction inside) was not worse than the GELU block (3 / 1, median ratio 0.93).

## 5. Parameter efficiency (H2), noise, specialisation (H7), cost (H6)

- **H2.** At about 300 parameters the chosen chemical model was within 10 % of the best
  baseline at about 1200 in 3 problems (`xor`, `nonchemical`, `langmuir`). The baseline at
  300 achieved the same in 3 problems. No difference.
- **High noise (20 %, 100 % data):** chemical better in 2, worse in 7.
- **H7.** The chemical mixture mostly stayed close to uniform: in 9 problems the largest
  mean weight was 0.26–0.33, against 0.25 for a uniform mixture. Where it specialised (`xor`, `interactions`, `nonchemical`, `langmuir`) it
  always chose substrate inhibition (weights 0.47–0.57). That is a rational function of
  degree (1, 2). The conventional mixture specialised in 2 problems.
- **H6** (width 32, training step / inference relative to GELU):

| Model | Training | Inference |
|---|---|---|
| chem2 (= trainable softsign) | 0.76 | 0.53 |
| chem_inhib | 1.00 | 0.93 |
| chem_auto | 1.10 | 1.35 |
| chem_comp | 1.04 | 1.38 |
| chem_mix | 5.2 | 2.2 |
| chem_order (non-integer power) | 6.5 | 7.6 |
| int_kinetic vs int_product | 1.68 | 1.21 |

![cost](../artifacts/hybrid/hybrid-v1/hybrid_cost.png)

## 6. Where differences come from (ablations, 13 problems, 100 % data)

| Comparison | Wins / losses | Median ratio | Reading |
|---|---|---|---|
| chem2 vs softsign (α fixed) | 4 / 1 | 0.92 | a trainable scale helps a little; still a trainable softsign |
| chem2 vs rational (Padé) | 4 / 7 | 1.24 | the general rational activation is better |
| chem2 (odd) vs `chem2_softplus` | 2 / 8 | 1.35 | the softplus extension works better than the odd one |
| chem_order vs chem2 | 7 / 0 | 0.90 | a trainable order helps, at 6.5× the cost |
| chem_mix vs mix_conv | 3 / 8 | 1.46 | the conventional mixture is better |
| res_chem vs res_conv | 0 / 10 | 1.34 | chemistry inside the residual block hurts |
| chem_first vs GELU | 0 / 13 | 194 | first-order kinetics is linear (as predicted) |

**Gradients and stability.** No non-finite gradient or prediction in any run; gradient
clipping was almost never active (≤ 0.2 % of steps); the best checkpoint was at a median of
2500–3200 of 4000 steps for every nonlinear model. The closed forms are numerically safe;
they are not better.

## 7. Exploratory observation (post hoc, not pre-registered)

Selecting the best of all 30 models on the *test* set, `chem2_softplus` (softplus followed
by the second-order saturation `c/(1 + αc)`) was the best in-distribution in 4 problems
(`exponential`, `arrhenius`, `langmuir`, `mm_inhibition`); `chem_inhib` in `xor`. This
selection uses the test set and is biased. The pre-registered selection on separate
validation data did choose `chem2_softplus` in 6 problems, where it won 1, lost 3 and tied
2. `chem2_softplus` is a known composition: a positive, saturating activation. Any claim
about it would need its own confirmatory study against other bounded positive activations.

## 8. Original BIRN (reference, not re-run)

Phase 3 (`docs/STATUS.md`): the ODE-solved static reactor network reached test R²
0.72–0.84 on Friedman #1, against 0.93 for an MLP, with 17–40 times the training time. The
closed-form layers here train at about the cost of an MLP. They are still not better than
conventional controls.

## 9. Conclusions

1. Chemical kinetics as activations gives known functions: softsign, ISRU, rational and
   logarithmic. All exact equivalences were verified numerically. A trainable rational
   activation, a cubic polynomial and a mixture of standard activations are at least as
   good.
2. Chemical interaction layers reduce to products and smooth minima. Their only gain over
   a product comes from the min-like saturation, which an explicit smooth minimum provides.
3. Inside a residual block the network uses the chemical branch and gets worse results.
4. No advantage in data efficiency, extrapolation, noise robustness or parameter
   efficiency was found outside problems whose formula already has the library's
   algebraic form.
5. Following the pre-registered rule, BIRN-Hybrid is not extended to real data, adaptive
   layers or recurrent hybrids.

## 10. Limitations

- Small networks (widths about 10–40, 2 hidden layers), one optimiser, 4000 steps, a
  4-value learning-rate grid; deeper networks or other training regimes were not tested.
- Synthetic problems with up to 10 inputs; 5 seeds per comparison.
- Models were selected on a separate calibration pool with 3 seeds. A poor selection can
  hide a good chemical variant; section 7 reports what an optimistic selection on the test
  set would show.
- The literature leads (`docs/LITERATURE.md` §7) are unverified (no web access).
