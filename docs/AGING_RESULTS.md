# aging-physics-v1 — results

_2026-12-11. Protocol: `docs/AGING_PROTOCOL.md` (frozen in commit `a03380a`). All 295 jobs (280
trained models + 15 oracle evaluations) ran from that clean commit; **0 failed**; about 2.4 h
of wall time per worker (two single-threaded workers). Tables are generated from
`artifacts/aging/aging-physics-v1/summary.json`. Sections marked **post hoc** were not part of
the frozen protocol; they explain results and do not change any decision._

## Outcome in brief

- **Correct physical knowledge gives a large, real advantage in this best-case setting.** The
  conventional mechanistic model meets the pre-registered rules for data efficiency (E1),
  extrapolation (E2) and mechanism recovery with full data (E3): with 5–10 training cells it is
  already at the error floor set by the 60 noisy context cycles, and it extrapolates to unseen
  temperatures and currents 3–5 times better than the best neural model.
- **BIRN-Physics (reaction network, rate laws learned) keeps only part of that advantage.** It
  meets E2 (5 of 6 extrapolation comparisons) but not E1 (1 of 3), E3 (SEI activation energy
  off by 6.2 kJ/mol at 100 cells) or E4, and it is neither better than nor non-inferior to the
  mechanistic model (E5). Learning 11 kinetic orders costs data: it needs 25–50 cells to
  approach what the mechanistic model does with 5–10, and it never reaches it for unseen
  currents.
- **The PINN, given the same equations as the mechanistic model, fails every endpoint**, its
  extrapolation error grows with more data, and it recovers activation energies with the wrong
  sign for plating. The semi-empirical model (common practice, mis-specified) fails E1, E3 and
  E4 and passes only 3 of 6 extrapolation comparisons.
- **E4 (noise) fails for every model, but mostly because of a flaw in my protocol**: the loss
  used fixed scales equal to the medium noise level. Post hoc, with the loss scaled by the true
  high noise, BIRN-Physics goes from 2.77 to 0.46 pp and the mechanistic model from 1.03 to
  0.44 pp, ahead of the Neural ODE (0.70 pp).
- **Identifiability.** Activation energies are not determined by any single cell: each cell
  sits at one temperature, so its own rate multiplier and the activation energy are
  confounded. They are pinned only by the population assumption that cell-to-cell variation
  is independent of temperature. The usual Fisher analysis with per-cell effects fixed
  understates their uncertainty by one to two orders of magnitude (post hoc).
- **No model, physical or not, handles a mechanism it does not contain** (`unmodelled`
  knee: every model ≈ 8 pp, the same as the true model without that mechanism).

## 1. Pre-registered decisions

| Model | E1 data efficiency | E2 extrapolation | E3 mechanisms (100 % / 10 %) | E4 noise | E5 vs mechanistic |
|---|---|---|---|---|---|
| BIRN-Physics | no (1/3) | **yes** (5/6) | no / no | no (0/2) | adds value: no; non-inferior: no (3 of 8 pairs within 1.2×) |
| Mechanistic (conventional) | **yes** (3/3) | **yes** (6/6) | **yes** / no | no (1/2) | — |
| PINN | no (0/3) | no (0/6) | no / no | no (0/2) | — |
| Semi-empirical | no (0/3) | no (3/6) | no / no | no (0/2) | — |

Counts in parentheses are the comparisons that met the rule (≥ 20 % lower mean error and better
in ≥ 4 of 5 paired seeds) against the best of GRU, LSTM and Neural ODE.

**BIRN-Physics, every comparison** (capacity RMSE in pp; A = BIRN-Physics, B = rival):

| Endpoint | Set @ fraction | Rival | A | B | A/B | Wins | Clearly better |
|---|---|---|---|---|---|---|---|
| E1 | 0.01 | lstm | 1.23 | 1.43 | 0.86 | 3/5 | no |
| E1 | 0.05 | neural_ode | 0.61 | 0.90 | 0.69 | 4/5 | yes |
| E1 | 0.1 | neural_ode | 0.49 | 0.60 | 0.81 | 3/5 | no |
| E2 | current@0.1 | neural_ode | 2.42 | 3.23 | 0.75 | 4/5 | yes |
| E2 | current@1.0 | gru | 1.06 | 2.55 | 0.41 | 5/5 | yes |
| E2 | kinetics@0.1 | neural_ode | 1.35 | 1.93 | 0.70 | 5/5 | yes |
| E2 | kinetics@1.0 | neural_ode | 1.31 | 2.19 | 0.60 | 5/5 | yes |
| E2 | temperature@0.1 | neural_ode | 1.72 | 1.21 | 1.43 | 3/5 | no |
| E2 | temperature@1.0 | neural_ode | 0.38 | 1.03 | 0.36 | 5/5 | yes |
| E4 | high | neural_ode | 2.77 | 0.93 | 2.97 | 0/5 | no |
| E4 | low | neural_ode | 0.42 | 0.61 | 0.69 | 3/5 | no |
| E5 | current@0.1 | mechanistic | 2.42 | 0.58 | 4.17 | 0/5 | no |
| E5 | current@1.0 | mechanistic | 1.06 | 0.54 | 1.97 | 0/5 | no |
| E5 | id@0.1 | mechanistic | 0.49 | 0.27 | 1.80 | 0/5 | no |
| E5 | id@1.0 | mechanistic | 0.32 | 0.27 | 1.19 | 0/5 | no |
| E5 | kinetics@0.1 | mechanistic | 1.35 | 1.27 | 1.07 | 2/5 | no |
| E5 | kinetics@1.0 | mechanistic | 1.31 | 1.22 | 1.07 | 0/5 | no |
| E5 | temperature@0.1 | mechanistic | 1.72 | 0.35 | 4.99 | 0/5 | no |
| E5 | temperature@1.0 | mechanistic | 0.38 | 0.23 | 1.63 | 0/5 | no |

**E3 details.** BIRN-Physics at 100 cells: |ΔEa| = 6.2 (SEI), 4.6 (plating), 2.3 (oxidation)
kJ/mol; SEI-share error 0.032; oxidation-charge error 0.096 → fails only the SEI activation
energy (tolerance 5). At 10 cells: 7.1 / 25.1 / 7.5 kJ/mol, share error 0.079 → fails. The
mechanistic model at 100 cells: 2.2 / 1.0 / 0.9 kJ/mol, 0.027, 0.073 → passes; at 10 cells
5.0 / 5.4 / 7.5 kJ/mol → fails on the oxidation activation energy.

## 2. Forecast errors (medium noise)

The dashed reference *true model* is the generator's own model with the true constants and the
true population spread; its error comes only from fitting each cell's three multipliers on 60
noisy cycles. It is a floor, not a competitor.

**In distribution** — capacity RMSE (pp), medium noise, mean ± SD over 5 seeds

| Model | 1 cell | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 1.23 ± 0.34 | 0.61 ± 0.11 | 0.49 ± 0.05 | 0.46 ± 0.04 | 0.38 ± 0.04 | 0.32 ± 0.02 |
| Mechanistic | 0.77 ± 0.07 | 0.32 ± 0.08 | 0.27 ± 0.01 | 0.29 ± 0.04 | 0.27 ± 0.03 | 0.27 ± 0.03 |
| PINN | 1.56 ± 0.76 | 0.77 ± 0.18 | 0.81 ± 0.21 | 1.07 ± 0.33 | 1.17 ± 0.29 | 1.04 ± 0.36 |
| Semi-empirical | 2.23 ± 1.10 | 1.49 ± 0.32 | 1.61 ± 0.23 | 1.13 ± 0.36 | 0.78 ± 0.17 | 0.61 ± 0.05 |
| Neural ODE | 1.95 ± 0.62 | 0.90 ± 0.34 | 0.60 ± 0.14 | 0.55 ± 0.08 | 0.52 ± 0.10 | 0.48 ± 0.05 |
| GRU | 1.69 ± 0.63 | 1.17 ± 0.36 | 1.06 ± 0.23 | 0.69 ± 0.18 | 0.50 ± 0.10 | 0.42 ± 0.11 |
| LSTM | 1.43 ± 0.38 | 1.33 ± 0.43 | 1.14 ± 0.27 | 0.99 ± 0.32 | 0.77 ± 0.07 | 0.79 ± 0.04 |
| *true model (floor)* | 0.27 ± 0.02 | 0.27 ± 0.02 | 0.27 ± 0.02 | 0.27 ± 0.02 | 0.27 ± 0.02 | 0.27 ± 0.02 |

**Unseen temperatures** — capacity RMSE (pp), medium noise, mean ± SD over 5 seeds

| Model | 1 cell | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 3.02 ± 2.07 | 1.85 ± 1.49 | 1.72 ± 1.59 | 0.88 ± 0.29 | 0.48 ± 0.07 | 0.38 ± 0.12 |
| Mechanistic | 1.99 ± 0.77 | 0.51 ± 0.33 | 0.35 ± 0.14 | 0.29 ± 0.06 | 0.26 ± 0.02 | 0.23 ± 0.03 |
| PINN | 3.19 ± 1.31 | 1.66 ± 0.42 | 1.92 ± 0.89 | 2.56 ± 1.11 | 2.73 ± 0.82 | 2.03 ± 0.73 |
| Semi-empirical | 2.68 ± 0.65 | 4.26 ± 4.14 | 2.67 ± 1.80 | 1.13 ± 0.15 | 0.90 ± 0.09 | 0.96 ± 0.08 |
| Neural ODE | 3.38 ± 1.15 | 1.35 ± 0.30 | 1.21 ± 0.35 | 1.35 ± 0.17 | 1.23 ± 0.18 | 1.03 ± 0.06 |
| GRU | 3.55 ± 1.13 | 2.35 ± 0.70 | 2.88 ± 0.98 | 1.86 ± 0.34 | 1.60 ± 0.65 | 1.29 ± 0.31 |
| LSTM | 3.25 ± 0.84 | 3.18 ± 1.22 | 3.01 ± 0.74 | 2.52 ± 0.67 | 2.26 ± 0.45 | 2.14 ± 0.46 |
| *true model (floor)* | 0.22 ± 0.03 | 0.22 ± 0.03 | 0.22 ± 0.03 | 0.22 ± 0.03 | 0.22 ± 0.03 | 0.22 ± 0.03 |

**Unseen charge currents** — capacity RMSE (pp), medium noise, mean ± SD over 5 seeds

| Model | 1 cell | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 4.80 ± 2.27 | 3.00 ± 1.26 | 2.42 ± 0.76 | 1.79 ± 0.72 | 1.25 ± 0.32 | 1.06 ± 0.31 |
| Mechanistic | 1.07 ± 0.24 | 0.68 ± 0.28 | 0.58 ± 0.11 | 0.67 ± 0.16 | 0.58 ± 0.05 | 0.54 ± 0.06 |
| PINN | 2.56 ± 1.38 | 2.43 ± 0.84 | 3.44 ± 1.32 | 4.30 ± 0.81 | 4.74 ± 0.76 | 4.68 ± 1.33 |
| Semi-empirical | 3.29 ± 2.84 | 6.11 ± 4.43 | 1.45 ± 1.23 | 1.48 ± 0.22 | 1.29 ± 0.09 | 1.10 ± 0.06 |
| Neural ODE | 4.93 ± 2.12 | 2.61 ± 1.26 | 3.23 ± 0.58 | 3.08 ± 0.56 | 2.70 ± 0.44 | 2.80 ± 0.33 |
| GRU | 5.21 ± 1.32 | 5.62 ± 2.64 | 5.05 ± 1.48 | 2.90 ± 0.48 | 2.64 ± 0.56 | 2.55 ± 0.25 |
| LSTM | 5.11 ± 1.68 | 6.10 ± 3.26 | 4.54 ± 1.56 | 3.95 ± 0.88 | 3.35 ± 0.45 | 3.33 ± 0.47 |
| *true model (floor)* | 0.54 ± 0.05 | 0.54 ± 0.05 | 0.54 ± 0.05 | 0.54 ± 0.05 | 0.54 ± 0.05 | 0.54 ± 0.05 |

**One rate constant ×3** — capacity RMSE (pp), medium noise, mean ± SD over 5 seeds

| Model | 1 cell | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 2.07 ± 0.79 | 1.35 ± 0.14 | 1.35 ± 0.18 | 1.29 ± 0.22 | 1.22 ± 0.09 | 1.31 ± 0.12 |
| Mechanistic | 0.75 ± 0.12 | 1.41 ± 0.09 | 1.27 ± 0.07 | 1.25 ± 0.06 | 1.20 ± 0.04 | 1.22 ± 0.04 |
| PINN | 3.06 ± 0.81 | 2.07 ± 0.55 | 2.06 ± 0.43 | 2.40 ± 0.59 | 2.72 ± 0.45 | 2.71 ± 0.67 |
| Semi-empirical | 2.52 ± 0.74 | 1.81 ± 0.12 | 1.77 ± 0.08 | 1.51 ± 0.11 | 1.48 ± 0.07 | 1.60 ± 0.07 |
| Neural ODE | 2.97 ± 0.69 | 2.15 ± 0.39 | 1.93 ± 0.19 | 2.05 ± 0.15 | 1.96 ± 0.17 | 2.19 ± 0.05 |
| GRU | 3.32 ± 0.35 | 3.59 ± 0.43 | 3.63 ± 0.10 | 3.12 ± 0.17 | 2.80 ± 0.17 | 2.76 ± 0.15 |
| LSTM | 3.42 ± 0.38 | 3.69 ± 0.58 | 3.82 ± 0.13 | 3.62 ± 0.12 | 3.55 ± 0.05 | 3.60 ± 0.07 |
| *true model (floor)* | 1.23 ± 0.03 | 1.23 ± 0.03 | 1.23 ± 0.03 | 1.23 ± 0.03 | 1.23 ± 0.03 | 1.23 ± 0.03 |

**Unmodelled knee (secondary)** — capacity RMSE (pp), medium noise, mean ± SD over 5 seeds

| Model | 1 cell | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 8.36 ± 0.73 | 8.01 ± 0.09 | 8.16 ± 0.12 | 8.18 ± 0.08 | 8.14 ± 0.03 | 8.06 ± 0.04 |
| Mechanistic | 7.82 ± 0.51 | 7.90 ± 0.05 | 7.99 ± 0.07 | 8.03 ± 0.08 | 8.00 ± 0.05 | 8.00 ± 0.03 |
| PINN | 7.26 ± 1.17 | 7.80 ± 0.43 | 7.92 ± 0.28 | 8.10 ± 0.39 | 8.24 ± 0.34 | 8.14 ± 0.46 |
| Semi-empirical | 6.96 ± 1.49 | 6.95 ± 0.20 | 6.86 ± 0.09 | 7.15 ± 0.21 | 7.43 ± 0.10 | 7.60 ± 0.03 |
| Neural ODE | 8.08 ± 1.23 | 7.67 ± 0.27 | 7.98 ± 0.20 | 8.05 ± 0.18 | 7.99 ± 0.20 | 7.98 ± 0.07 |
| GRU | 7.43 ± 0.79 | 8.00 ± 0.27 | 8.29 ± 0.06 | 8.03 ± 0.13 | 7.84 ± 0.09 | 7.99 ± 0.15 |
| LSTM | 7.82 ± 0.70 | 8.26 ± 0.32 | 8.24 ± 0.07 | 8.18 ± 0.20 | 8.06 ± 0.10 | 8.20 ± 0.06 |
| *true model (floor)* | 7.97 ± 0.03 | 7.97 ± 0.03 | 7.97 ± 0.03 | 7.97 ± 0.03 | 7.97 ± 0.03 | 7.97 ± 0.03 |

Readings:

1. **With correct physics, 5–10 cells suffice.** The mechanistic model reaches the floor in
   distribution at 10 cells (0.27 pp), is close to it on unseen temperatures from 25 cells
   (0.29 pp; floor 0.22) and on unseen currents from 10 cells (0.58 pp; floor 0.54). The best
   neural model at 100 cells is 1.6× (in distribution), 4.5× (temperatures) and 4.7×
   (currents) worse.
2. **One cell is not enough for anything that depends on temperature.** With a single training
   cell (a single temperature) the activation energies are unidentifiable; every physical model
   returns roughly its initial value (≈ 50 kJ/mol, wrong sign for plating) and temperature
   extrapolation fails (mechanistic 2.0 pp vs 0.23 pp at 100 cells).
3. **BIRN-Physics is a data-hungry version of the mechanistic model.** In distribution it is
   1.6–1.9× worse up to 10 cells and 1.2× worse at 100; on unseen temperatures it needs 50 cells
   to get below 0.5 pp (the mechanistic model: 10); on unseen currents it stays at twice the mechanistic error even at 100 cells (its learned
   current order is 1.75 instead of 2 and the error is amplified at 1.4–2 C).
4. **The neural models learn the training distribution but not the physics.** Their error in
   distribution falls with data (GRU 1.7 → 0.42 pp) while their extrapolation error stays high
   (GRU 2.5–2.8 pp on unseen currents and kinetics at 100 cells). The Neural ODE is the best of
   them, probably because it shares the latent-per-cell structure of the physical models.
5. **`kinetics` has a high floor (1.23 pp).** From 60 context cycles the SEI ×3 and oxidation ×3
   groups are recognised (mean fitted latents 1.16 and 0.90 for the mechanistic model; truth
   ln 3 = 1.10), but the plating ×3 group is not (0.25): plating is still small early in life
   because it grows with the SEI. Physical models reach this floor; neural models stay 1.8–2.9×
   above it at 100 cells. With one training cell the latent prior is uninformative and the mechanistic model
   does better on this set (0.75 pp) than with more cells — shrinkage towards the training
   population helps in distribution and hurts here.
6. **`unmodelled`:** all models ≈ 8 pp, the same as the true model, which also lacks the knee.
   No architecture recovers a mechanism it was not given; the semi-empirical model is slightly
   better (6.9–7.6 pp) only because its mis-specified power law bends earlier.

## 3. Mechanisms and kinetic constants

**Kinetic constants** (medium noise; mean ± SD over 5 seeds; truth: Ea_s 35, Ea_p −45, Ea_o 60 kJ/mol, α 2)

| Model | cells | Ea_s | Ea_p | Ea_o | α | SEI-share error (id) | oxidation rel. error (id) |
|---|---|---|---|---|---|---|---|
| **BIRN-Physics** | 1 | 39.3 ± 29.8 | 66.9 ± 51.5 | 54.8 ± 7.1 | -0.40 ± 0.54 | 0.206 | 0.25 |
| **BIRN-Physics** | 5 | 38.7 ± 14.5 | -29.1 ± 18.1 | 53.0 ± 16.8 | 0.81 ± 0.61 | 0.110 | 0.16 |
| **BIRN-Physics** | 10 | 31.9 ± 8.5 | -19.9 ± 9.0 | 54.7 ± 10.8 | 1.03 ± 0.27 | 0.079 | 0.12 |
| **BIRN-Physics** | 25 | 34.4 ± 3.1 | -27.6 ± 7.8 | 58.8 ± 4.8 | 1.28 ± 0.25 | 0.054 | 0.10 |
| **BIRN-Physics** | 50 | 38.6 ± 1.9 | -35.6 ± 4.5 | 59.4 ± 2.5 | 1.56 ± 0.15 | 0.038 | 0.09 |
| **BIRN-Physics** | 100 | 41.2 ± 4.8 | -40.4 ± 2.1 | 57.8 ± 2.6 | 1.75 ± 0.11 | 0.032 | 0.10 |
| Mechanistic | 1 | 53.0 ± 5.7 | 39.6 ± 8.3 | 51.6 ± 4.5 | 1.15 ± 0.20 | 0.099 | 0.19 |
| Mechanistic | 5 | 34.4 ± 12.4 | -44.8 ± 17.7 | 47.5 ± 19.0 | 2.01 ± 0.14 | 0.034 | 0.11 |
| Mechanistic | 10 | 32.0 ± 5.6 | -48.0 ± 7.9 | 58.3 ± 12.5 | 1.98 ± 0.11 | 0.028 | 0.09 |
| Mechanistic | 25 | 32.8 ± 1.6 | -44.0 ± 3.2 | 60.9 ± 5.1 | 1.99 ± 0.11 | 0.028 | 0.08 |
| Mechanistic | 50 | 37.2 ± 1.6 | -46.3 ± 3.5 | 60.0 ± 1.8 | 2.05 ± 0.02 | 0.027 | 0.08 |
| Mechanistic | 100 | 37.2 ± 0.5 | -44.7 ± 1.5 | 59.4 ± 1.2 | 2.00 ± 0.03 | 0.027 | 0.07 |
| PINN | 1 | 54.4 ± 5.7 | 32.8 ± 8.0 | 49.3 ± 11.8 | 1.04 ± 0.41 | 0.190 | 0.40 |
| PINN | 5 | 32.0 ± 9.1 | -0.7 ± 13.7 | 40.7 ± 11.5 | 0.99 ± 0.06 | 0.144 | 0.30 |
| PINN | 10 | 26.5 ± 9.2 | 1.7 ± 19.0 | 42.8 ± 9.1 | 0.75 ± 0.29 | 0.146 | 0.29 |
| PINN | 25 | 27.6 ± 4.7 | 14.4 ± 14.3 | 43.6 ± 4.6 | 0.60 ± 0.13 | 0.185 | 0.27 |
| PINN | 50 | 29.4 ± 2.7 | 17.9 ± 13.8 | 41.3 ± 2.2 | 0.56 ± 0.15 | 0.207 | 0.21 |
| PINN | 100 | 25.3 ± 2.5 | 7.3 ± 14.1 | 42.8 ± 2.4 | 0.55 ± 0.26 | 0.204 | 0.17 |
| Semi-empirical | 1 | 48.6 ± 11.5 | -37.1 ± 116.8 | 48.7 ± 6.5 | 2.66 ± 2.72 | 0.391 | 0.40 |
| Semi-empirical | 5 | 37.5 ± 18.9 | -126.2 ± 28.4 | 32.0 ± 12.1 | 4.58 ± 0.83 | 0.243 | 0.24 |
| Semi-empirical | 10 | 33.0 ± 10.6 | -115.6 ± 22.1 | 41.9 ± 10.6 | 4.33 ± 0.37 | 0.263 | 0.23 |
| Semi-empirical | 25 | 36.0 ± 5.9 | -41.9 ± 8.4 | 46.6 ± 4.1 | 2.48 ± 0.22 | 0.190 | 0.24 |
| Semi-empirical | 50 | 39.9 ± 4.6 | -48.8 ± 4.1 | 42.1 ± 1.4 | 2.58 ± 0.08 | 0.155 | 0.27 |
| Semi-empirical | 100 | 42.8 ± 1.0 | -61.8 ± 3.0 | 46.8 ± 1.9 | 2.95 ± 0.04 | 0.122 | 0.21 |

**Mechanism attribution on every set** (medium noise, 100 cells): SEI-share abs. error / oxidation-charge rel. error

| Model | id | temperature | current | kinetics |
|---|---|---|---|---|
| **BIRN-Physics** | 0.032 / 0.10 | 0.026 / 0.24 | 0.029 / 0.16 | 0.084 / 0.16 |
| Mechanistic | 0.027 / 0.07 | 0.017 / 0.09 | 0.019 / 0.11 | 0.080 / 0.13 |
| PINN | 0.204 / 0.17 | 0.279 / 0.86 | 0.083 / 0.15 | 0.170 / 0.25 |
| Semi-empirical | 0.122 / 0.21 | 0.141 / 1.00 | 0.133 / 0.18 | 0.141 / 0.22 |

- The mechanistic model recovers the plating current order (2.00 ± 0.03) and all three
  activation energies within 2.2 kJ/mol at 100 cells, and the share of lithium lost to SEI vs
  dead lithium within 0.03 on every set except `kinetics` (0.08, where the plating shift is not
  recognised from the context).
- BIRN-Physics recovers the mechanism shares almost as well (≤ 0.032 except on `kinetics`, 0.084)
  and the oxidation charge within 10–24 %, but its kinetic orders converge slowly (current order
  1.03 at 10 cells, 1.75 at 100; truth 2) and its SEI activation energy is biased high at
  100 cells (41.2 ± 4.8).
- The PINN does not recover the mechanisms: SEI-share error 0.08–0.28 at 100 cells, plating
  activation energy +2 to +18 kJ/mol from 10 cells on (truth −45), current order 0.55–0.75. Its network fits the data while the soft
  residual is not driven to zero, so the constants are not determined by the physics.
- Per-cell multipliers in distribution: fitted latents correlate with the true multipliers at
  0.97 (SEI) and 0.78 (oxidation) for the mechanistic model, but only 0.12 for plating.

## 4. Identifiability

**Identifiability** (Fisher information on the training cells, medians over seeds): condition number; Cramér–Rao SE (kJ/mol) of Ea_s / Ea_p / Ea_o

| Model | noise | cells | condition no. | SE Ea_s | SE Ea_p | SE Ea_o |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | high | 10 | 1.9e+08 | 1.7 | 4.9 | 17.2 |
| **BIRN-Physics** | low | 10 | 5.6e+06 | 0.2 | 0.5 | 0.3 |
| **BIRN-Physics** | medium | 1 | 8.6e+305 | 224.6 | 1284.4 | 102.6 |
| **BIRN-Physics** | medium | 5 | 1.9e+08 | 1.1 | 6.6 | 4.3 |
| **BIRN-Physics** | medium | 10 | 2.1e+07 | 0.6 | 1.5 | 2.9 |
| **BIRN-Physics** | medium | 25 | 1.7e+07 | 0.3 | 0.9 | 2.1 |
| **BIRN-Physics** | medium | 50 | 1.6e+07 | 0.2 | 0.5 | 1.3 |
| **BIRN-Physics** | medium | 100 | 1.9e+07 | 0.1 | 0.3 | 0.9 |
| Mechanistic | high | 10 | 2.3e+04 | 1.3 | 3.3 | 23.6 |
| Mechanistic | low | 10 | 5.2e+02 | 0.1 | 0.3 | 0.3 |
| Mechanistic | medium | 1 | 1.0e+305 | 0.2 | 0.2 | 1.2 |
| Mechanistic | medium | 5 | 6.9e+03 | 0.6 | 1.8 | 4.3 |
| Mechanistic | medium | 10 | 3.2e+03 | 0.4 | 1.0 | 2.6 |
| Mechanistic | medium | 25 | 2.6e+03 | 0.2 | 0.4 | 1.6 |
| Mechanistic | medium | 50 | 2.5e+03 | 0.1 | 0.3 | 1.1 |
| Mechanistic | medium | 100 | 2.4e+03 | 0.1 | 0.2 | 0.8 |

**Post hoc 1 — finite-sample Arrhenius slope of the training pool.** Regressing the true log
multipliers of the 100 pool cells on the Arrhenius coordinate gives +1.86 (SEI),
-0.93 (plating) and -0.10 (oxidation) kJ/mol. The activation energies
that best describe this particular pool are therefore 36.9, −45.9 and 59.9 kJ/mol; the
mechanistic estimates at 100 cells (37.2 ± 0.5, −44.7 ± 1.5, 59.4 ± 1.2) match them. The
"bias" against the nominal values is in the sample, not in the estimator.

**Post hoc 2 — conditional vs marginal Fisher information** (refits identical to the frozen runs,
replicate 0; standard error in kJ/mol, conditional = per-cell latents fixed / marginal = latents
free with their N(0, 1) training prior):

| Model | Cells | Ea_s | Ea_p | Ea_o |
|---|---|---|---|---|
| Mechanistic | 10 | 0.43 / 46.5 | 0.99 / 46.8 | 3.19 / 46.6 |
| Mechanistic | 25 | 0.17 / 23.1 | 0.42 / 23.9 | 1.50 / 23.1 |
| Mechanistic | 100 | 0.09 / 12.2 | 0.18 / 12.2 | 0.78 / 12.3 |
| BIRN-Physics | 10 | 0.53 / 46.7 | 1.38 / 52.6 | 3.33 / 46.8 |
| BIRN-Physics | 25 | 0.24 / 23.9 | 0.74 / 31.9 | 1.71 / 23.9 |
| BIRN-Physics | 100 | 0.14 / 12.2 | 0.34 / 14.1 | 0.91 / 12.3 |

The marginal standard errors are 15–140 times larger and fall only as 1/√cells: a cell at a
single temperature carries no information about an activation energy once its own rate
multiplier is free. The estimates are identified only through the population model (latents
independent of temperature, with a given spread). With the true spread (0.2 instead of the
training prior 1) the marginal errors would be roughly five times smaller (approximate), of the
same order as the spread of estimates over seeds (e.g. ±5.6 kJ/mol for the mechanistic SEI at
10 cells). The
condition numbers of the conditional Fisher matrix (≈ 3e3 mechanistic, ≈ 2e7 BIRN-Physics)
also show that the learned kinetic orders of BIRN-Physics create nearly flat directions.

**Consequence for experiment design** (not tested here): activation energies are identified
directly only if individual cells experience more than one temperature (temperature steps
within a test), not by testing more cells at fixed temperatures.

## 5. Noise

**Noise robustness** — capacity RMSE (pp), 10 training cells, mean ± SD

| Model | id low | id med | id high | temperature low | temperature med | temperature high | current low | current med | current high | kinetics low | kinetics med | kinetics high |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BIRN-Physics** | 0.42 | 0.49 | 2.77 | 1.04 | 1.72 | 3.29 | 2.13 | 2.42 | 4.73 | 1.33 | 1.35 | 3.39 |
| Mechanistic | 0.24 | 0.27 | 1.03 | 0.37 | 0.35 | 1.23 | 0.38 | 0.58 | 3.19 | 1.28 | 1.27 | 2.10 |
| PINN | 0.81 | 0.81 | 0.99 | 1.95 | 1.92 | 2.04 | 3.44 | 3.44 | 3.53 | 2.08 | 2.06 | 2.14 |
| Semi-empirical | 1.61 | 1.61 | 2.25 | 2.49 | 2.67 | 7.73 | 0.91 | 1.45 | 11.27 | 1.79 | 1.77 | 2.54 |
| Neural ODE | 0.61 | 0.60 | 0.93 | 1.23 | 1.21 | 1.59 | 3.02 | 3.23 | 2.32 | 1.99 | 1.93 | 2.07 |
| GRU | 1.03 | 1.06 | 1.10 | 2.82 | 2.88 | 2.61 | 5.12 | 5.05 | 5.95 | 3.69 | 3.63 | 3.76 |
| LSTM | 1.13 | 1.14 | 1.21 | 2.84 | 3.01 | 3.04 | 4.49 | 4.54 | 4.92 | 3.79 | 3.82 | 3.76 |
| *true model (floor)* | 0.22 | 0.27 | 1.08 | 0.20 | 0.22 | 1.22 | 0.26 | 0.54 | 3.49 | 1.20 | 1.23 | 2.13 |

**Post hoc 3 — loss scaled by the true noise.** The frozen loss uses scales equal to the medium
noise level for every level. At high noise this makes the context fit trust 60 very noisy
cycles about 10× (capacity) and 100× (inefficiency) more than it should relative to the
latent prior. Repeating the high-noise block with the loss scaled by the true high-noise
standard deviations (four models, same seeds; GRU and LSTM not re-run), capacity RMSE in pp,
frozen → correctly scaled:

| Model | id | temperature | current | kinetics |
|---|---|---|---|---|
| oracle | 1.08 → 0.42 | 1.22 → 0.50 | 3.49 → 0.82 | 2.13 → 1.79 |
| mechanistic | 1.03 → 0.44 | 1.23 → 0.77 | 3.19 → 1.17 | 2.10 → 1.81 |
| birn_physics | 2.77 → 0.46 | 3.29 → 0.88 | 4.73 → 1.91 | 3.39 → 1.84 |
| neural_ode | 0.93 → 0.70 | 1.59 → 1.38 | 2.32 → 3.49 | 2.07 → 2.67 |

With correct weighting the physical models are again ahead of the Neural ODE in distribution
(0.44–0.46 vs 0.70 pp) and on unseen temperatures and currents. The frozen E4 failure is
therefore mainly a consequence of the loss weighting chosen in the protocol, which treated
all noise levels alike; knowing the measurement noise matters as much as knowing the
mechanism. This is exploratory and does not change the registered outcome.

## 6. Cost

**Cost** (two single-threaded workers sharing 2 cores)

| Model | global parameters | latent per cell | training s at 1 / 10 / 100 cells | evaluation s per run (110 test cells) | clipped predictions | failed runs |
|---|---|---|---|---|---|---|
| **BIRN-Physics** | 20 | 3 | 9 / 11 / 39 | 0.5 | 0 | 0 |
| Mechanistic | 8 | 3 | 8 / 9 / 16 | 0.2 | 0 | 0 |
| PINN | 1419 | 3 | 63 / 112 / 151 | 68.9 | 0 | 0 |
| Semi-empirical | 8 | 3 | 7 / 7 / 15 | 0.2 | 8284 | 0 |
| Neural ODE | 1552 | 3 | 16 / 48 / 56 | 1.5 | 0 | 0 |
| GRU | 3938 | 0 | 13 / 75 / 102 | 0.1 | 0 | 0 |
| LSTM | 5186 | 0 | 17 / 97 / 126 | 0.1 | 0 | 0 |

- The closed-form physical models are the cheapest to train (8–39 s with L-BFGS) and to
  evaluate (< 1 s for 110 test cells), with 8–20 global parameters.
- The PINN is the most expensive (63–151 s per training run plus ≈ 69 s per evaluation for its
  per-cell adaptation) and the least accurate physical model.
- The semi-empirical model produced 1 628 capacity predictions outside [0, 1.2] (clipped before
  scoring) — its power laws diverge outside the training conditions.

## 7. Negative results and limitations

- BIRN-Physics, the project's own architecture, does not beat the conventional mechanistic model
  anywhere and is not non-inferior to it in 5 of 8 comparisons. Its only advantage over the
  mechanistic model is that it did not need the rate-law forms; the price is a much larger data
  requirement.
- The PINN result depends on one configuration (residual weight 1, 3000 Adam steps, learning rate
  selected from five values, 400 adaptation steps). Better PINN training schemes exist; this is a
  negative result for this configuration, not for PINNs in general.
- **Best case for physics:** the generator's mechanisms are in the model family of the mechanistic
  model and BIRN-Physics. Real cells contain unknown mechanisms; the `unmodelled` set shows that
  no model then helps, and the mis-specified semi-empirical model loses most of the advantage.
- Protocol flaw found after the run: fixed loss scales across noise levels (§5). The low-noise
  block is affected in the opposite direction (the data are under-weighted), probably mildly.
- Per-cell variation was simulated as independent of temperature, which is exactly the
  assumption that identifies the activation energies (§4); real variation may not satisfy it.
- One synthetic chemistry, one context length (60 of 600 cycles), constant conditions within a
  cell, Gaussian independent noise, 100 training cells at most, one validation set of 10 cells
  for every fraction.

## 8. Answer to the question

Is there a real scientific advantage in building physicochemical knowledge into the
architecture when data are scarce and knowledge is abundant? **In this best-case setting, yes —
but only when the knowledge includes the rate laws.** The conventional mechanistic model, which
knows them, learns from 5–10 cells, extrapolates to unseen temperatures, currents and kinetic
constants, and recovers mechanism shares and activation energies; neural models do none of this
well. Knowing only the reaction network and conservation (BIRN-Physics) recovers part of the
advantage — mainly extrapolation with enough data — at a large cost in data. Imposing the same
equations softly (PINN) did not work here. The limits are set less by the architecture than by
identifiability: a single cell at a single temperature cannot fix an activation energy, early
life hides plating, and the population assumptions and noise model decide how much each cell's
history can say.

## 9. Files

- `artifacts/aging/aging-physics-v1/`: `results_w0.jsonl`, `results_w1.jsonl` (one row per job),
  `summary.json`, `manifest_w*.json`, `posthoc_identifiability.json`,
  `posthoc_high_noise_true_scales.json`, figures `aging-physics-v1_data_efficiency.png`,
  `aging-physics-v1_noise.png`, `aging-physics-v1_recovery.png` (Git-ignored).
- Post hoc scripts: `benchmarks/aging/posthoc_identifiability.py`,
  `benchmarks/aging/posthoc_noise_scales.py`.
