# Mathematics as implemented

This document describes the equations that the code **currently implements**. Library users need
§2–4, §7, §11, §15 and §16; the other sections belong to research modules.
The broader specification is `docs/PROJECT_MASTER.md` §4; anything listed there but not
here is not implemented yet.

## 1. Notation

| Symbol | Shape | Meaning | Code |
|---|---|---|---|
| `N` | — | number of compartments | `CompartmentNetwork.n_compartments` |
| `m` | — | number of species | `ReactionNetwork.n_species` |
| `R` | — | number of reactions | `ReactionNetwork.n_reactions` |
| `V_i` | `(N,)` | fixed volume of compartment `i`, `> 0` | `volumes` |
| `n_i` | `(N, m)` | amounts (**ODE state**) | `Trajectory.amounts` |
| `c_i = n_i / V_i` | `(N, m)` | concentrations | `Trajectory.concentrations` |
| `ν^r`, `ν^p` | `(m, R)` | reactant orders, product coefficients (nonnegative integers) | `reactant_orders`, `product_coefficients` |
| `S = ν^p − ν^r` | `(m, R)` | net stoichiometric matrix | `stoichiometric_matrix` |
| `k_i` | `(R,)` or `(N, R)` | rate constants, `≥ 0` | `NetworkParameters.rate_constants` |
| `g_e` | `(E, m)` | membrane / edge conductances, `≥ 0` (volume/time) | `passive_conductance`, `directed_conductance` |
| `F_i` | `(N,)` | volumetric throughflow, `F_in = F_out = F_i ≥ 0` | `flow_rate` |
| `c_in,i` | `(N, m)` | feed concentration | `feed_concentration` |

All quantities may be dimensionless. Units, when physical, must be consistent:
amount, volume, time; rates in amount/(volume·time).

## 2. Compartment balance

For every compartment `i`:

```text
dn_i/dt = V_i S r(c_i; k_i)                                   reaction
        − Σ_{e=(i,j) ∈ P} g_e ⊙ (c_i − c_j) + Σ_{e=(j,i) ∈ P} g_e ⊙ (c_j − c_i)   passive exchange
        − Σ_{e=(i→j) ∈ D} g_e ⊙ c_i         + Σ_{e=(j→i) ∈ D} g_e ⊙ c_j         directed transport
        + F_i c_in,i − F_i c_i                                 throughflow
```

`⊙` is the elementwise product over species. `P` is the set of undirected membranes
(each stored once as `(i, j)` with `i < j`), `D` the set of directed edges.

* **Batch reactor:** `N = 1`, no edges, no throughflow.
* **Constant-volume CSTR:** throughflow with equal inlet and outlet flow `F_i`, so `V_i`
  is constant and `dc_i/dt = S r + (F_i/V_i)(c_in,i − c_i)`.
* **Compartments with selective membranes:** species-specific `g_e,s`; setting
  `g_e,s = 0` makes the membrane impermeable to species `s`.

Transport carries solute only; it does not move volume. Convective volumetric flow between
compartments (tanks in series with `F` leaving one tank and entering the next) is **not**
implemented; it requires a volume balance and is planned with the PFR approximation.

## 3. Kinetics

Elementary mass action with fixed integer orders:

```text
r_l(c) = k_l Π_s c_s^{ν^r_{s,l}}
```

* Catalysts appear in `ν^r` and `ν^p` with equal coefficients: they enter the rate but have
  zero net stoichiometry (e.g. `A + M_fast → P + M_fast`).
* An empty reactant side is a zero-order source with constant rate `k_l`.
* Powers use `lax.integer_pow` over the nonzero orders only: `∂r/∂c` is finite at `c = 0`
  and slightly negative states (explicit-solver overshoot) give finite rates. **No clipping.**

Positive parameterization (outside the balances): `k = k_floor + softplus(θ)`, inverse
`θ = x + log(−expm1(−x))` with `x = k − k_floor`. In floating point the result is
`≥ k_floor` (it saturates to `k_floor` for very negative `θ`).

## 4. Invariants and accounting

**Closed systems.** If `w ∈ ℝ^m` satisfies `wᵀS = 0` and there is no throughflow, then

```text
d/dt Σ_i wᵀ n_i = Σ_i V_i wᵀ S r_i + wᵀ(Σ_i transport_i) = 0,
```

because every transport flux is subtracted once and added once. `conservation_laws(S)`
returns an orthonormal basis of `{w : wᵀS = 0}` (SVD-based; not necessarily nonnegative).
Totals are evaluated in **amounts**, so unequal volumes are handled correctly.

**Runge–Kutta property.** Every Runge–Kutta method preserves linear invariants of the
vector field exactly in exact arithmetic, independently of step size. Therefore a small
conservation residual verifies the **balance structure**, not the **accuracy** of the
solution (Phase 1 measured a coarse-RK4 run with drift `8.9e-16` but a `4.2e-2` deviation
from the accurate solution; see `docs/STATUS.md`).

**Open systems.** `simulate(..., track_exchange=True)` augments the state with

```text
dξ_i/dt   = V_i r_i          (reaction extents, amount; analogue of kMC event counters)
dIn_i/dt  = F_i c_in,i       (cumulative feed)
dOut_i/dt = F_i c_i          (cumulative withdrawal)
```

so that the network-wide species balance closes exactly (linear invariant of the
augmented system):

```text
Σ_i [n_i(t) − n_i(0)] = S Σ_i ξ_i(t) + Σ_i [In_i(t) − Out_i(t)].
```

`species_balance_residual` reports the maximum violation.

## 5. Reference motifs

| Motif | Reactions | Conserved |
|---|---|---|
| `first_order_decay` | `A → B` | `A + B` |
| `bimolecular` | `A + B → P` | `A + P`, `B + P` |
| `memory_motif` | `A ⇄ M_fast`, `A ⇄ M_slow`, `A + M_fast → P + M_fast`, `P → A` | `A + M_fast + M_slow + P` |
| `memory_motif_linear` | same, with `A → P` replacing the catalytic step | same |

## 6. Analytic references used in tests

* `A → B`: `c_A = c_A0 e^{−kt}`; sensitivity `∂c_A(T)/∂k = −T c_A0 e^{−kT}`.
* `A + B → P`, `d = b0 − a0 ≠ 0`: `a(t) = d a0 / (b0 e^{kdt} − a0)`; `d = 0`: `a = a0/(1 + k a0 t)`.
* CSTR with `A → B`, `D = F/V`: `c_A = c_A,ss + (c_A0 − c_A,ss) e^{−(D+k)t}`,
  `c_A,ss = D c_in / (D + k)`; total `c_A + c_B = c_in + (T0 − c_in) e^{−Dt}`
  (B relaxes on the slower `1/D` time scale).
* Passive exchange, two compartments: `Δ = c_1 − c_2 = Δ0 e^{−g(1/V_1 + 1/V_2)t}`,
  `c_eq = (V_1 c_1 + V_2 c_2)/(V_1 + V_2)`, `c_1 = c_eq + V_2/(V_1+V_2) Δ`,
  `c_2 = c_eq − V_1/(V_1+V_2) Δ`.
* Directed transport `0 → 1`: `n_0 = n_0(0) e^{−gt/V_0}`, `n_1 = n_1(0) + n_0(0)(1 − e^{−gt/V_0})`.

## 7. Integration and differentiation

* `rk4`: classical RK4, `rk4_substeps` equal steps per output interval (`lax.scan` +
  `fori_loop`), global error `O(h⁴)` (observed order 4.03–4.06 in the asymptotic range).
* `tsit5`, `dopri5`: Diffrax explicit adaptive RK with PID step control; `kvaerno5`:
  Diffrax implicit ESDIRK for stiff problems.
* Gradients: reverse-mode autodiff through the solver (discretize-then-optimize; Diffrax
  default `RecursiveCheckpointAdjoint`). Validated against analytic sensitivities, central
  finite differences of the same discrete map, and fine-step references.
* Failure: adaptive solves raise on failure by default (`throw=True`); with
  `throw=False` the result has `success = False` and must be discarded by the caller.

## 8. Trainable models (Phase 2)

Implemented in `birn.network`. Both models use the balances of §2 unchanged; only how
inputs enter and how outputs are read differ. `θ` are unconstrained trainable arrays,
`σ₊ = softplus` (§3).

**Parameters.** `k = σ₊(θ_k)` with shape `(N, R)` (per-compartment kinetics), conductances
`g = σ₊(θ_g)`, encoder `E = σ₊(θ_E) ≥ 0` of shape `(n_inputs, N)`, bias `b = σ₊(θ_b) ≥ 0`
of shape `(N,)`, readout `W ∈ ℝ^{(N·m) × n_out}`, `w₀ ∈ ℝ^{n_out}`. Sequence models add
flows `F = σ₊(θ_F)`. Volumes are fixed to 1. Initial values: `k` log-uniform on
`[0.1, 10]`, `g` log-uniform on `[0.1, 1]`, `E` uniform on `[0.2, 1]`, `b = 0.1`, residence
times `V/F` log-uniform on `[1, 10]`, `W ~ N(0, 0.1²)`, `w₀ = 0`.

**Static model** (closed batch network; input `x ∈ ℝ^{n_in}`, `x ≥ 0`):

```text
c_i,A(0) = b_i + Σ_j x_j E_ji ,   c_i,s(0) = 0 for s ≠ A
c(T)     = solution of §2 at the horizon T (no throughflow)
ŷ        = W ᵀ vec(c(T)) + w₀
```

**Sequence model** (CSTR network; input sequence `u_0 … u_{L−1}`, `u_n ≥ 0`, each held
constant over an interval of duration `Δ`):

```text
c_in,i,A(t) = b_i + Σ_j u_n,j E_ji      for t ∈ [nΔ, (n+1)Δ),  c_in,i,s = 0 for s ≠ A
n((n+1)Δ)   = Integrate(f, n(nΔ), Δ)    (state carried across intervals, n(0) = 0)
ŷ_n         = W ᵀ vec(c((n+1)Δ)) + w₀
```

`ŷ_n` depends only on `u_0 … u_n` (causal; tested). Because the state starts at zero, the
first steps of every sequence or training window are a transient and are excluded from
losses and metrics (washout).

**Properties and caveats.**

* With the linear-only motif every balance is linear, so `c(T)` is **affine in `x`** (and
  the sequence model is a linear time-invariant filter of `u`); any nonlinearity therefore
  comes from the kinetics. Tested to relative 1e-10.
* With the memory motif the map is nonlinear, but **weakly so at small concentrations**:
  at initialization the relative deviation from affinity was only 2.7e-4–5.9e-4. Mass-action
  networks are close to linear when the bilinear term `k A M_fast` is small compared with the
  first-order terms, so learning nonlinear functions requires larger concentrations, which
  makes the system stiffer (see D-0020).
* The readout is linear and shared across BIRN variants, so it cannot by itself supply the
  nonlinearity being tested.
* Training integrates with adaptive Tsit5 (`rtol 1e-6`, `atol 1e-8`); a failed solve turns
  the output into NaN, which the training loop records as a failed run.

## 9. Compartments as a structured monolithic network (Phase 3)

**Proposition.** Let a closed compartment network have equal volumes `V`, kinetics `S, ν^r`,
rate constants `k_i`, passive membranes with conductances `g_e` and directed edges with
conductances `h_e`. Define the monolithic network over the `N·m` species copies `s@i` with

```text
for every compartment i and reaction l:   Σ_s ν^r_{s,l} s@i  →  Σ_s ν^p_{s,l} s@i      rate constant k_{i,l}
for every membrane e = (i, j), species s:  s@i → s@j  and  s@j → s@i                    rate constant g_{e,s} / V
for every directed edge e = (i → j):       s@i → s@j                                     rate constant h_{e,s} / V
```

Then the concentration trajectories of the two systems coincide: `c_{s@i}(t) = c_{i,s}(t)`.

*Proof sketch.* Dividing the balance of §2 by `V`, the reaction term of compartment `i` is
the mass-action rate of the copied reactions; the passive flux contributes
`−(g/V) c_{i,s} + (g/V) c_{j,s}` to `dc_{i,s}/dt`, which is exactly the net rate of the pair
of first-order conversions; the directed flux contributes `−(h/V) c_{i,s}` to the source and
`+(h/V) c_{i,s}` to the target, the rate of the single conversion. ∎

**Consequences.** (i) Compartmentalization adds no new dynamical class: it is a constraint
(prior) on a larger reaction network — nonlinear steps act only within a block, copies of a
species are coupled only linearly, and species identity is shared across blocks.
(ii) H2 is therefore a question about the *usefulness of this prior*, which Phase 3 tests
against an unstructured network with the same number of states and reactions
(`motifs.random_conversion_network`). (iii) With unequal volumes the copies carry different
volume factors and the map acts on amounts rather than concentrations; throughflow maps to
zero-order sources and first-order sinks. Only the closed, equal-volume case is implemented
(`birn.equivalence.to_monolithic`) and tested (agreement 1e-10 on a 3-compartment network
with passive and directed transport).

## 10. Variable-projection training (Phase 3b)

The models are *separable*: outputs are linear in the readout `(W, w₀)` given the features
`Φ(θ)` (final concentrations, or concentrations at every interval), where `θ` collects
kinetics, transport, flows and encoder. Variable projection eliminates the linear part:

```text
Z(θ)      = standardize(Φ(θ))                       (batch mean, sqrt(var + 1e-12))
W*(θ)     = (Zᵀ Z + α n I)⁻¹ Zᵀ (y − ȳ)             (closed form, differentiable)
L(θ)      = ‖ y − ȳ − Z(θ) W*(θ) ‖² / n             minimized over θ only (Adam)
```

Gradients flow through the linear solve (`birn.readout.ridge_fit`; matches scikit-learn
`Ridge(α n)` to 1e-8). After training, the readout is refitted on the full training split
with α chosen on validation. This is the classical treatment of separable nonlinear least
squares (Golub–Pereyra variable projection); it is a training procedure, not a change of
model class.

## 11. Exact process primitives (`birn.plant`, BIRN-Plant Phase 1)

Signal-mode units use the time convention of §8: `u_j` is held over `[t_j, t_j + Δt)` and
feature `j` is the state at the end of that interval.

**Mixed tank (exact fading memory).** `dm/dt = a (u − m)`, `a = Q/V = 1/τ ≥ 0`:

```text
m_{j+1} = m_j + g (u_j − m_j),      g = 1 − exp(−a Δt) = −expm1(−a Δt)
```

A convex combination of `m_j` and `u_j` (positivity preserving); `a = 0` leaves the state
unchanged. A bank of `K` tanks with rates `a_k` is a diagonal linear state-space model.
Bounded parameterisation: `τ = τ_min + (τ_max − τ_min) σ(ρ)`.

**Tanks in series.** `dc_1/dt = a_1 (u − c_1)`, `dc_k/dt = a_k (c_{k−1} − c_k)`, i.e.
`dx/dt = A x + B u` with `A` lower bidiagonal (`A_kk = −a_k`, `A_{k,k−1} = a_k`) and
`B = a_1 e_1`. Exact zero-order-hold transition from one matrix exponential:

```text
exp( [[A, B], [0, 0]] Δt ) = [[A_d, B_d], [0, 1]],      x_{j+1} = A_d x_j + B_d u_j
```

`[A_d | B_d]` is nonnegative with unit row sums. With `w_k = 1/a_k` (holdup per unit flow),
`wᵀA = −e_Nᵀ` and `wᵀB = 1`: the inventory changes at rate inlet minus outlet. For identical
stages, `a = N/T`, the outlet residence-time density is the Erlang density

```text
E_N(t) = a^N t^(N−1) exp(−a t) / (N−1)!,      mean T,      variance T² / N
```

and stage `k` answers a unit step with the regularized incomplete gamma function `P(k, a t)`.
A finite cascade is a gamma filter (the gamma memory), not plug flow. Updating the tanks one
after another with exact single-tank steps and the upstream state frozen is a first-order
splitting, not this transition (tested: error ratio → 2 when the step is halved).

**Pure delay (signal mode).** For a delay `τ = d + α` in sampling intervals, `d = ⌊τ⌋`:

```text
z_j = (1 − α) u_{j−d} + α u_{j−d−1}
```

Piecewise linear in `τ` with derivative `u_{j−d−1} − u_{j−d}` inside `(d, d+1)`; the
derivative jumps at integer `τ`, where automatic differentiation returns the right-hand
value. Storage is `max_delay + 2` samples per channel. No material inventory is tracked.

**Second-order batch conversion.** `dA/dt = −k A²` gives `A(t) = A_0 / (1 + k t A_0)`; as a
feature map `f(x) = x / (1 + κ x)`, `κ = k t ≥ 0`, `x ≥ 0`. Only `κ` is identifiable.

**Routing.** Signal mixer: `z = Σ_j softmax(a)_j u_j`. Physical mixer:
`Q_o = Σ_j Q_j`, `c_o = Σ_j Q_j c_j / Q_o` (inactive stream with `c_o = 0` when `Q_o = 0`).
Splitter: `Q_k = β_k Q`, same composition. Ideal separator: `j_{s,k} = α_{s,k} j_s`,
`Σ_k α_{s,k} = 1`. The physical units conserve every species flux exactly; they do not assert
that a separation is feasible.

## 12. Synthetic ageing study (`birn.aging`, `aging-physics-v1`)

Cycle `n` with conditions `(T, I_c, I_d)`, cycle time `dt = 1/I_c + 1/I_d + 1 h`, Arrhenius
factor `A(T, Ea) = exp(−Ea/R (1/T − 1/T_ref))`, `T_ref = 298.15 K`. States `Q` (cyclable
lithium), `s` (SEI lithium, `s(0) = S0 = 0.005`), `D` (dead lithium), `E` (oxidizable
electrolyte). Bookkeeping shared by the generator and the state-space physical models:

```text
loss_n = min(ds_n + dD_n, Q_n)          Qd_n = Q_n − loss_n      (observed capacity)
Qc_n = Q_n + q_n                         eps_n = (loss_n + q_n) / (Q_n + q_n)
Q_{n+1} = Qd_n,  s_{n+1} = s_n + ds_n,  D_{n+1} = D_n + dD_n,  E_{n+1} = max(E_n − γ q_n, 0)
```

so `Q + s + D = 1 + S0` exactly (lithium conservation; tested to 1e-12).

**Generator / mechanistic model** (`m` = per-cell multipliers, `exp(z)` in the models):

```text
SEI:       ds/dt = k_s A(T,Ea_s) m_s / s      ⇒  ds_n = sqrt(s_n² + 2 k_s A m_s dt) − s_n
plating:   dD_n  = k_p A(T,Ea_p) m_p I_c^α (s_n / 0.05) Q_n
oxidation: q_n   = k_o A(T,Ea_o) m_o E_n / I_c
```

**BIRN-Physics** (generalized mass action, every order learned; `a ∈ (−3, 0)`, other orders
in `(−3, 3)`):

```text
ds/dt = c_s s^a,   c_s = k_1 A(T,Ea_1) e^{z_1} Q^{b_1} E^{c_1} I_c^{d_1}   (frozen over the cycle)
       ⇒ s_{n+1} = (s_n^{1−a} + (1 − a) c_s dt)^{1/(1−a)}                 (exact)
dD_n = k_2 A(T,Ea_2) e^{z_2} s^{a_2} Q^{b_2} E^{c_2} I_c^{d_2}
q_n  = k_3 A(T,Ea_3) e^{z_3} s^{a_3} Q^{b_3} E^{c_3} I_c^{d_3}
```

With `a = −1`, `(a_2, b_2, c_2, d_2) = (1, 1, 0, α)`, `(a_3, b_3, c_3, d_3) = (0, 0, 1, −1)` and
zero for the remaining orders it reproduces the generator exactly.

**Semi-empirical model** (no states): `LLI(n) = A_s A(T,E_s) e^{z_1} (n dt)^ζ + A_p A(T,E_p)
e^{z_2} I_c^α n`, `Q_n = 1 − LLI(n)`, constant `q = A_o A(T,E_o) e^{z_3} / I_c`.

**PINN**: states from a network of `τ = n/N`, conditions and `z` with built-in initial
conditions and conservation; residuals of the mechanistic ODEs in cycle number,
`r = (dx/dτ)/N − f(x)`, normalised by 1e-4 per cycle and penalised with weight 1.

**Identifiability.** For the global parameters `θ` with per-cell latents fixed, the
Gauss–Newton Fisher information is `F = Jᵀ J` with `J = ∂r/∂θ` and residuals scaled by the
true noise standard deviations; Cramér–Rao standard errors are `sqrt(diag(F⁺))`. A small
eigenvalue of `F` is a direction in parameter space that the training data do not determine.

## 13. Design and inference for interrogation (`birn.interrogation`, `interrogation-v1`)

**Protocols.** A cell's protocol is piecewise constant: segment `k` (50 cycles) has
temperature `T_k` and charge rate `I_{c,k}`; the per-cycle transitions of §12 are applied with
the conditions of the current cycle, so the textbook models stay exact on varying protocols.

**Posterior as least squares.** For hypothesis `h` with active global parameters `θ_h` and
per-cell log multipliers `z_c`, the negative log posterior is `½‖r(x)‖²` with
`r = [ (Q − Q̂)/σ̂_Q, (ε − ε̂)/σ̂_ε, (θ_h − μ_h)/s_h, z/0.3 ]`. It is minimised by
Levenberg–Marquardt. With `J = ∂r/∂x` at the MAP `x̂`, the Laplace approximation gives
`log p(y | h) ≈ −½‖r(x̂)‖² − Σ log s_h − 3B log 0.3 − ½ log det(JᵀJ) + const`, where the
constant (likelihood normalisation with the same `σ̂` for every hypothesis) cancels in the
posterior `p(h | y) ∝ p(y | h)`. Marginal standard errors are `sqrt(diag((JᵀJ)⁻¹))` for the
`θ` block, i.e. with the latents integrated out.

**Noise from data.** For a smooth signal the second difference `Δ²y_n = Δ²f_n + e_{n+1} −
2e_n + e_{n−1}` is dominated by noise of variance `6σ²`; `σ̂ = 1.4826 · MAD(Δ²y) / √6`
(robust to the jumps at segment boundaries), pooled over the cells of a campaign.

**Marginal cell information.** For one cell with protocol `u`, `J_u = ∂(outputs/σ)/∂(θ, z)`
and `F = J_uᵀ J_u = [[F_θθ, F_θz], [F_zθ, F_zz]]`. Eliminating the cell's latents with
their prior gives `M_u = F_θθ − F_θz (F_zz + I/0.3²)⁻¹ F_zθ`. Cells are independent, so a
design's posterior precision is `A = P0 + Σ_c M_{u_c}` with `P0` the prior precision.

**Criteria.** D: `E_θ[log det A]`. Ds for the parameter subset `s`:
`E_θ[−log det (A⁻¹)_ss]`, the information about `s` after accounting for all other
parameters. `E_θ` is the average over 32 prior draws (pseudo-Bayesian design). The D criterion is
monotone submodular in the set of cells (log det of a sum of PSD terms), so greedy selection
has the usual `1 − 1/e` guarantee; the Ds criterion has no such guarantee. Designs are built
greedily, allowing repeated protocols, so a design for `B` cells is the prefix of the design
for `B + 1`.

**Detection statistics.** (i) Block misfit: with standardised residuals averaged over blocks
of `L = 10` cycles, `b = √L · mean`, `T = (Σ b² − n_b)/√(2 n_b)` (≈ N(0,1) for white residuals;
fitted parameters shift it, hence empirical thresholds). (ii) Relaxation: `Δ = min_h ½‖r_h‖² −
½‖r_BIRN‖²`, the improvement in negative log posterior when the rate laws are relaxed to
generalized mass action. For nested models `2Δ` would be a likelihood-ratio statistic; here
the priors differ and BIRN lacks crosstalk, so thresholds are calibrated empirically.

**Monotone BIRN orders.** Orders in the reactant amounts `Q` and `E` are
`3 tanh(0.05 softplus(u/0.05)/3) ∈ [0, 3)`, so `r ∝ Q^a E^b` cannot diverge as `Q` or `E`
→ 0; a textbook zero order is represented by `u = −0.15` (order 0.0024).

## 14. Chemical layers for neural networks (`birn.hybrid`, `hybrid-v1`)

**Single-species maps.** For `dc/dt = −k c^n` with `c(0) = c0` and `α = k t`:
`n = 1`: `c = c0 e^{−α}` (linear in `c0`: no nonlinearity); `n = 2`: `c = c0/(1 + α c0)`;
general `n > 1`: `c = c0 (1 + (n−1) α c0^{n−1})^{−1/(n−1)}`. Nonlinearity in the input
concentration appears only from second order on. Autocatalysis `A + B → 2B` with
`A(0) = a`, `B(0) = c0` and `τ = k t`: `B = c0 (a + c0)/(c0 + a e^{−(a+c0)τ})`.
Competition `A → P1` (k1) and `2A → P2` (k2): `A(t) = k1 c0 e^{−k1 t}/(k1 + k2 c0 (1 −
e^{−k1 t}))` and `P1 = (k1/k2) ln(1 + (k2/k1) c0 (1 − e^{−k1 t}))`. Substrate inhibition is a
rate law, `v = c/(1 + a c + b c²)`.

**Signed inputs.** Each map is `f(c) = c h(c)` with `h(0)` finite; the odd extension
`f̃(x) = x h(|x|)` is continuous, odd and has slope `h(0)` at 0 (differentiating
`sign(x) f(|x|)` automatically gives 0 at 0). `f̃` for `n = 2` is `x/(1 + α|x|)`
(softsign) and for `n = 3` is `x/√(1 + 2α x²)` (ISRU).

**A + B ⇌ P.** With extent `x`, `x' = kf (a − x)(b − x) − kr x`, a Riccati equation with
roots `x1 ≤ x2` of the right-hand side, `x1 x2 = ab`, `x1 + x2 = (kf(a+b) + kr)/kf`, and
discriminant `D = kf²(a−b)² + 2 kf kr (a+b) + kr² > 0` for `kr > 0`. With
`φ = kf t (1 − e^{−δ})/δ`, `δ = t √D`: `x(t) = x1 x2 φ/(1 + x1 φ)`. The stable root is
`x1 = 2 kf a b/(kf(a+b) + kr + √D)`; `(1 − e^{−δ})/δ` is evaluated with `expm1` and a
series near 0, so `a = b` is handled. Limits: `x ≈ kf t a b` for small `kf t` (a product);
`x → min(a, b)` for `kr → 0`, `t → ∞`; `x → x1` (equilibrium, a smooth minimum) for `t → ∞`.

**Residual block.** `h + λ B(h)` with `λ = 0` at initialisation equals the plain network;
`∂L/∂λ = ⟨∂L/∂h_out, B(h)⟩ ≠ 0` in general, so λ moves and the branch parameters then
receive gradients.

## 15. Graphs in `birn.lab`

**Physical graphs** are solved as one coupled system with the balance of §2. With `n_i = c_i V_i`:

```text
dn_i/dt = V_i S r(c_i) + F_i (c_in,i − c_i) + Σ_e B_ie J_e
r_ir = k_ir Π_s c_is^a_sr                       a: reactant coefficients, S = b − a
passive  i — j:  J = g ⊙ (c_i − c_j)            directed i → j:  J = g ⊙ c_i
```

`B_ie` is −1 at the source and +1 at the destination, so transfers cancel in the sum over vessels. For
every `w` with `wᵀS = 0` the total `wᵀn` changes only through feeds. Diagnostics, all in mol:

- `balance_residual`: largest error of `Σ_i Δn_i = S Σ_i ξ_i + Σ_i (in_i − out_i)`, where extents `ξ`, inflow
  and outflow are integrated with the state;
- `invariant_drift`: largest change of `wᵀn` for an orthonormal basis of conserved `w` (closed graphs).

Units: `k` of a reaction of order `q` is in `mol^(1−q) L^(q−1) s⁻¹`; `g` and `F` are in L/s.

**Signal graphs** are evaluated unit by unit in topological order. Each unit sees the full input sequence
and is causal, so this equals a step-by-step evaluation.

| Unit | Update over interval `j` of length `Δt_j` |
|---|---|
| `tank` | `z ← z + (1 − e^(−λΔt_j)) (u_j − z)`, computed with `expm1` |
| `cascade` | `x ← A_d(Δt_j) x + B_d(Δt_j) u_j`, the exact coupled transition of §11 with rates `N/τ` |
| `delay` | `u_(j−d)`, or the padding value when `j < d` |
| `batch_map` | `u_j / (1 + κ u_j)`, `u_j ≥ 0`, `κ ≥ 0` |
| `mix` | `Σ_i w_i u_(i,j)` |

From rest, the outlet of a cascade answers a unit step with
`1 − e^(−Nt/τ) Σ_(m<N) (Nt/τ)^m / m!`. Two `tank` nodes in a row use the first one's end-of-interval value
as a held input of the second: a discrete composition, different from a cascade of two stages.

**Time axes.** Signal row `j` is the value at the end of interval `j`. Physical row 0 is the initial
state. To align a physical trajectory with interval-end targets, drop row 0 explicitly.

**Readout.** For target `p` with scored rows `y` and features standardized by their training mean and
deviation, `H`:

```text
min_(w,b)  |y − H w − b|² + α |w|²
```

The intercept is not penalized. Each target is solved on its own scored rows, without an explicit
inverse. This is `birn.readout.ridge_fit` (§10) with its penalty `α·n` rescaled to `α`.

## 16. Trained graph parameters (`birn.lab.estimate`)

Each trainable number `θ` is written as a function of a free number `ρ`: `log(1 + e^ρ)` (`softplus`),
`low + (high − low) / (1 + e^(−ρ))` (`bounded`), `ρ` (`identity`), or a softmax over the weights of a mixer.

**Loss.** With features `H(θ)` standardized by training rows, targets `k = 1..K` and scales `s_k`:

```text
J(θ) = Σ_k s_k⁻² min_(w,b) [ |y_k − H(θ) w − b|² + α |w|² ]        readout
J(θ) = Σ_k s_k⁻² |y_k − h_k(θ)|²                                   method "none"
```

`s_k` is the known noise, or the standard deviation of the target in the training rows. The inner minimum is
solved exactly (§10), so the search runs over `θ` alone. Levenberg-Marquardt (Optimistix) minimizes `J` from
every start, with derivatives through the exact updates and through the inner solution. The lowest `J` wins;
among equal values the earliest start wins.

**Interval of one parameter.** `J_p(v)` is the minimum of `J` with that parameter held at `v` and every other
number fitted again. The interval is the connected set around the estimate where

```text
J_p(v) − J_min ≤ q_χ²(1)                            known noise
J_p(v) − J_min ≤ q_F(1, ν) · J_min / ν              noise estimated, ν = rows − fitted numbers
```

with `q` the 95 % quantile. The search goes outwards in `log θ`, in the logit of a bounded value or in the
value of an `identity` weight, and ends after a factor `10⁴` (a share `10⁻⁴` from a bound). If `J_p` never
crosses the threshold, that side has no limit and is reported as `None`.

For one linear parameter this is the usual t interval. Here it is approximate, and it is measured in
`benchmarks/library/interval_coverage.py`.
