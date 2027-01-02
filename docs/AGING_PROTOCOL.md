# aging-physics-v1 — protocol

_Frozen 2026-12-11, before any evaluation on the experiment's test cells. Configuration:
`configs/aging/aging_physics_v1.json`. Code: `src/birn/aging/`, `benchmarks/aging/`.
Decision record: `docs/DECISIONS.md` D-0039. Supersedes the unfrozen draft `phase4a`
(D-0032), whose files are kept._

## 1. Question

After the negative results of BIRN and BIRN-Plant on generic tasks, Carlos asked
(2026-12-10) for a different hypothesis: **does building physicochemical knowledge into the
architecture let a model learn from few data, extrapolate to unseen conditions and recover
the mechanisms**, in a problem where data are scarce and physical knowledge is abundant?
The goal is to find out whether a real scientific advantage exists, not to show that BIRN
wins.

**What this experiment can and cannot show.** The data come from known mechanisms that the
physical models contain (the mechanistic model and BIRN-Physics represent the generator
exactly for some parameter values; tested to 1e-12). It therefore measures the **best case**
for physical knowledge: correct structure, imperfect constants, finite noisy data. A real
cell contains mechanisms that no model lists; the `unmodelled` test set and the
mis-specified semi-empirical model give only a first indication of that risk.

## 2. Synthetic cells (`birn.aging.generator`, NumPy, independent of the models)

Normalized capacity units, time in hours, one cycle = charge `1/I_c` h, discharge `1/I_d` h,
rest 1 h. States: cyclable lithium `Q`, SEI lithium `s` (formation layer `S0 = 0.005`), dead
lithium `D`, oxidizable electrolyte `E`. Total lithium `Q + s + D = 1 + S0` is conserved.
Arrhenius factor `A(T, Ea) = exp(-Ea/R (1/T - 1/298.15 K))`.

| Mechanism | Law (per cycle) | True constants |
|---|---|---|
| SEI growth, diffusion limited (consumes lithium, continuous in time) | `ds/dt = k_s A(T,Ea_s) m_s / s`, closed form `s' = sqrt(s^2 + 2 k_s A m_s dt)` | `k_s = 1.2e-6 /h`, `Ea_s = 35 kJ/mol` |
| Lithium plating → dead lithium (during charge) | `dD = k_p A(T,Ea_p) m_p I_c^alpha (s/0.05) Q` | `k_p = 1e-4`, `Ea_p = −45 kJ/mol` (faster when cold), `alpha = 2` |
| Electrolyte oxidation (parasitic; no lithium loss) | `q = k_o A(T,Ea_o) m_o E / I_c`, `E' = max(E − gamma q, 0)` | `k_o = 6.5e-5 /h`, `Ea_o = 60 kJ/mol`, `gamma = 8` |

Observations per cycle: discharge capacity `Qd = Q − ds − dD` and coulombic inefficiency
`eps = 1 − Qd/Qc` with `Qc = Q + q`. Lithium loss appears in both; oxidation only in `eps`.
Per-cell multipliers `m = (m_s, m_p, m_o)` are log-normal (sd 0.2) unless stated.

**Sets** (600 cycles each; seeds `data_seed + offset`):

| Set | Cells | Conditions | Role |
|---|---|---|---|
| train pool | 100 | T 15–35 °C, I_c 0.3–1.0 C, I_d 0.5–1.0 C | training subsets |
| val | 10 | same | early stopping / model selection |
| `id` | 20 | same | in distribution |
| `temperature` | 20 | 10 cells 0–8 °C, 10 cells 42–50 °C | extrapolation in temperature |
| `current` | 20 | T 20–30 °C, I_c 1.4–2.0 C | extrapolation in current |
| `kinetics` | 30 | in distribution, one multiplier × 3 (10 cells per mechanism) | extrapolation in kinetic constants |
| `unmodelled` | 20 | in distribution + loss of active material, `Q_meas = min(Qd, 1 − c (n/N)^3)`, `c` 0.25–0.45 | secondary: a knee no model contains |

Typical in-distribution cell after 600 cycles: capacity 0.90, lithium lost to SEI 0.072 and
to dead lithium 0.029 (SEI share 0.73), oxidation charge 0.050. The share is 0.43 in the cold
cells and 0.31 at high current, so the extrapolation sets change which mechanism dominates.

**Noise** (independent Gaussian, per replicate and set): low σ_Q = 0.001, σ_eps = 1e-5
(high-precision coulometry); medium 0.003 and 1e-4; high 0.01 and 1e-3 (similar to the CE
scatter of the Stanford/Sakuu cells).

## 3. Task

For a new cell: given its conditions `(T, I_c, I_d)` and its first **60** cycles of noisy
observations, forecast capacity and `eps` for cycles 61–600. Scored against the noise-free
truth. **Data fraction = fraction of the 100 training cells**: 1 %, 5 %, 10 %, 25 %, 50 %,
100 % → 1, 5, 10, 25, 50, 100 cells, nested within each replicate. The validation set (10
cells) is the same for every fraction; this favours the models that need early stopping most
(the neural ones) and is therefore conservative for the physical hypothesis.

## 4. Models and the knowledge each one receives

| Model | Knowledge | Global parameters | Training |
|---|---|---|---|
| `mechanistic` (conventional) | mechanisms, states, lithium balance, Arrhenius, **the rate-law forms**; constants unknown | 8 | full-batch L-BFGS, 1500 iterations |
| `pinn` | the same equations as `mechanistic`, as a soft physics residual on a neural representation of the states; constants learned jointly | 8 + 1 411 (network) | mini-batch Adam, 3000 steps |
| `birn_physics` | mechanisms as a **reaction network** (species, stoichiometry, when each reaction acts), lithium balance, Arrhenius, passivating SEI (order in `s` ≤ 0); **rate laws unknown** — generalized mass action with learned kinetic orders in `s, Q, E, I_c`, bounded to (−3, 3) | 19 (20 stored; the SEI order in `s` has its own parameter, so one stored entry is unused) | full-batch L-BFGS, 1500 iterations |
| `semi_empirical` (common practice) | power laws in time and in throughput, constant parasitic charge, Arrhenius; mis-specified on purpose | 8 | full-batch L-BFGS, 1500 iterations |
| `neural_ode` | none (MLP vector field on a 4-dimensional latent state; explicit Euler, one step per cycle) | 1 552 | mini-batch Adam, 3000 steps |
| `gru`, `lstm` | none (read conditions, cycle index and lagged context observations) | 3 938 / 5 186 | mini-batch Adam, 3000 steps |

Fairness rules:

1. **No model receives true parameter values.** Initial values are generic and computed from
   the training data with the same rule for every physical model: the observed lithium loss is
   split equally between SEI and plating, the remaining inefficiency is attributed to the
   parasitic reaction, every activation energy starts at 50 kJ/mol (`tests/test_aging_models`
   checks it). BIRN starts from mass-action orders (1 in the consumed reactant, 0 otherwise)
   and an SEI order of −1.5 (centre of its range).
2. **BIRN-Physics receives less physical knowledge than the mechanistic model and the PINN**,
   never more. Its extra parameters (kinetic orders) are what it must learn instead.
3. **Same information about each cell.** Latent models (all except GRU/LSTM) have a
   3-dimensional per-cell latent fitted on the training cells jointly with the global
   parameters and, for a new cell, on its 60 context cycles only (MAP, 300 Adam steps). The
   prior scale is empirical Bayes: the root mean square of the model's own training latents
   (1 when fewer than 3 training cells). For physical models the latents multiply the three
   rate constants; for the Neural ODE they are an unconstrained input. The PINN additionally
   adapts its network to each new cell (context data + physics residual over the whole
   horizon, 400 steps); this is how a PINN uses its equations at new conditions, and it uses
   no test labels. GRU/LSTM read the context observations as inputs.
4. **Same loss** for every model: mean over cycles and cells of
   `((Q̂ − Q)/0.003)²/2 + ((ε̂ − ε)/1e-4)²/2` (fixed scales equal to the medium noise level),
   plus the latent prior; the PINN adds its residual term (weight 1).
5. **Optimiser appropriate to each model class.** Full-batch L-BFGS for the three closed-form
   physical models (standard for few-parameter mechanistic fits; calibration showed that
   mini-batch Adam left the likelihood 328 units above that of the true parameters), mini-batch
   Adam (batch 16, gradient clipping 1.0) for the neural models. Learning rates of the Adam
   models were selected once on separate calibration cells (§8). The parameters with the
   best validation forecast error among the evaluations (every 150 L-BFGS iterations or 300
   Adam steps) are kept. Cost is reported for every model.
6. Predictions are clipped to `[0, 1.2]` (capacity) and `[−0.01, 0.1]` (`eps`) before scoring,
   and the number of clipped values is reported; non-finite predictions count as clipped.

**Reference (not a competitor): `oracle`** = the mechanistic model with the true global
parameters and the true population spread of the multipliers (prior sd 0.2), latents fitted on
the context like every latent model. It is the error floor that the 60 noisy context cycles
allow.

## 5. Design and seeds

| Block | Noise | Fractions | Replicates |
|---|---|---|---|
| data efficiency + extrapolation | medium | 1, 5, 10, 25, 50, 100 % | 0–4 |
| robustness | low, high | 10 % | 0–4 |

Each replicate fixes the training subset (permutation seed 7000 + r), the noise realisation
of every set (seed 5000 + 100·level + 10·r + set index) and the model initialisation seed
(r). All models of a replicate see exactly the same data: comparisons are paired. 280 trained
models + 15 oracle evaluations; every trained model is evaluated once on every test set.

## 6. Metrics

- **Primary:** capacity forecast RMSE over cycles 61–600, per cell, in percentage points of
  nominal capacity, averaged over the cells of a set.
- Secondary: `eps` forecast RMSE (ppm); capacity error at cycle 600.
- **Mechanisms** (models with mechanism states: mechanistic, PINN, BIRN-Physics,
  semi-empirical): absolute error of the SEI share of lithium loss at cycle 600
  (`(s − S0)/((s − S0) + D)`); relative error of the cumulative oxidation charge; absolute
  errors of lithium lost to SEI and to dead lithium; per-cell latent vs. true log multiplier
  (correlation, and the mean latent of each shifted group in `kinetics`).
- **Kinetic constants:** `Ea_s`, `Ea_p`, `Ea_o`, plating current order, and the per-cycle rate
  of each mechanism at a common reference state, against the truth.
- **Identifiability** (mechanistic and BIRN-Physics): Gauss–Newton Fisher information of the
  global parameters on the training cells (per-cell latents fixed), its eigenvalues and
  condition number, Cramér–Rao standard errors of the activation energies, the weakest
  direction; and the spread of estimates over replicates.
- **Cost:** training wall time (2 workers, one CPU thread each), compile time, evaluation
  time (including latent fitting / PINN adaptation), number of global parameters.

## 7. Pre-registered decision rules

"A is clearly better than B" on a set: mean primary metric of A ≤ 0.8 × that of B **and** A
better in at least 4 of the 5 paired replicates (a failed run counts as an infinite error).
The black-box rival at a given fraction and set is the best of GRU, LSTM and Neural ODE by
mean.

| Endpoint | Subject: BIRN-Physics | Supported if |
|---|---|---|
| E1 data efficiency | vs best black box, `id`, medium noise, at 1 %, 5 %, 10 % | clearly better at ≥ 2 of the 3 fractions |
| E2 extrapolation | vs best black box, `temperature`, `current`, `kinetics`, medium noise, at 10 % and 100 % | clearly better in ≥ 4 of the 6 (set, fraction) pairs |
| E3 mechanism recovery | medium noise, at 100 % (and reported at 10 %) | mean absolute error ≤ 5 kJ/mol for `Ea_s` and `Ea_o` and ≤ 10 kJ/mol for `Ea_p`; mean SEI-share error on `id` ≤ 0.05; mean relative error of total oxidation charge on `id` ≤ 0.20 — all three |
| E4 noise robustness | vs best black box, `id`, 10 %, low and high noise | clearly better at both levels |
| E5 value beyond the conventional model | vs `mechanistic`, `id` + 3 extrapolation sets, 10 % and 100 % (8 pairs) | *adds value* if clearly better in ≥ 1 pair; *non-inferior* if its mean ≤ 1.2 × the mechanistic mean in all 8 pairs |

The same E1–E4 rules are applied to the mechanistic model, the PINN and the semi-empirical
model and reported (the question concerns physical knowledge in general; BIRN-Physics is the
project's own architecture). `unmodelled` and the secondary metrics are reported without a
rule.

**Prior expectations (written before running).** E1 and E2 are likely supported for
`mechanistic` and probably for `birn_physics`, because both contain the generator; the
exceptions should be 1 training cell (a single temperature makes the activation energies
unidentifiable, so temperature extrapolation should fail) and possibly current
extrapolation. E3 likely holds at 100 % for `Ea_s` and `Ea_o`; `Ea_p` is expected to be weakly
identified (calibration showed a flat likelihood valley from −27 to −47 kJ/mol with 25 cells).
At high noise every model is expected to lose most of the oxidation information. E5: BIRN
is not expected to beat the correctly specified mechanistic model; non-inferiority at 10 %
is doubtful because it has 11 more parameters. The PINN is expected to be the weakest
physical model. All models are expected to fail on `unmodelled`.

## 8. What was seen before freezing (calibration cells only)

All design checks used **calibration cells** generated with a different data seed (91001–91005
in exploratory scripts, 99000 + offsets in `--part calibrate`), never the experiment's cells.
Observed: (1) BIRN-Physics with unbounded orders diverged at unseen temperatures → orders
bounded and SEI constrained to be passivating; (2) the latent prior N(0, 1) made even the true
model err by 3.1 pp at high noise (0.37 pp at medium) → empirical-Bayes prior; (3) mini-batch
Adam did not converge for the mechanistic fit → L-BFGS for closed-form models; (4) the
activation energies are stored in units of 50 kJ/mol so that they are order-one parameters.
Learning rates selected on the calibration cells: PINN 1e-3, Neural ODE 1e-3, GRU 1e-2,
LSTM 1e-3 (values and grid in D-0039). No rule, metric, set or model was changed
after seeing any test-set number of this experiment.

## 9. Budget

At most 4 h of wall time per worker, two single-threaded workers (≤ 8 CPU-hours); estimated
about 3 h from calibration timings (per training run at 25 cells: closed-form physical
models 14–25 s, Neural ODE 55 s, GRU 95 s, LSTM 115 s, PINN 150 s). The runner stops when the budget is reached and the
summary marks incomplete comparisons.

## 10. Reproduction

```text
python benchmarks/aging/run.py --part run --worker 0 --workers 2 --single-thread
python benchmarks/aging/run.py --part run --worker 1 --workers 2 --single-thread
python benchmarks/aging/run.py --part summary
```
