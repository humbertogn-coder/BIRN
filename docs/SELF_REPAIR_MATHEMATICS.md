# self-repair-v1 — mathematics

Code: `birn.recovery`; properties marked **[tested]** are in `tests/recovery`.

**Base step (unchanged).** `(I + diag(lam) + L(D)) x' = x + W u + b`; `J = D (x'_i - x'_j)`;
`D' = D_min + (D - D_min) e^{-beta} + (1 - e^{-beta}) D_max F(J)`, `F = J^2 / (K^2 + J^2)`. The
specification's `alpha` is `beta D_max`; its general Hill exponent is fixed at 2.

**Damage.** With unit mask `m`, `x <- m x`, `D_ij <- m_i m_j D_ij` before and after each step. The
drive reaching a dead node is discarded because its conductances are zero. Setting removed states
to 1000 changes no later value, for all five model families **[tested]**; with no damage the
masked model equals the original bit for bit **[tested]**.

**R1.** `D <- D exp(gamma (H_i + H_j)/2)`, `H_i = (C_ref - C_i)/C_ref`: the exact flow for frozen
`H`. Growth stops when `C_i` reaches `C_ref`; `gamma = 0` is the identity **[tested]**.

**R2.** `D <- (1 - rho) D + rho B r / sum(r)`, `r = (|J| + 1e-3)^p` on surviving edges. `B` is
the mean total conductance of the intact network (fixed, one stored number) or the current total
(adaptive, conserved **[tested]**). Adds no dynamic state.

**R4.** All node pairs are stored. A dormant pair opens at `D = 0.01` if both ends survive, one
is below 90 % of `C_ref`, and `S = |x_i - x_j| / (K + |x_i - x_j|) > theta`. `D = 0` marks
dormancy. Overhead: 117 extra edge states for the 36 active ones.

**R5.** A lost edge restarts at the mean surviving conductance of its surviving end (grand mean
if both ends were lost); the node restarts at its local equilibrium
`x = (b + sum D x_j) / (lam + sum D)`. It reads only survivors **[tested]**, plus the
trained static parameters of the lost compartment.

**Why redistribution cannot restore a lost value.** Each edge stores a separate leaky integral
of its own flux. After loss, survivors evolve by their own law; nothing in it depends on the lost
integral. By the data-processing inequality, local dynamics can keep or lose what the
survivors encode about the episode, never add to it. Repair can therefore only improve *access*: it
returns the network to the operating point its trained encoder and readout expect. This is
what the decoder experiment shows.
