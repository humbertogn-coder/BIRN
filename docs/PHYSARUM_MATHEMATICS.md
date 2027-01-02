# BIRN-Physarum — mathematics and equivalences

Code: `birn.physarum`. Every statement marked **[tested]** is checked in `tests/test_physarum.py`.

## 1. Two transport formulations that must not be mixed

Graph with incidence matrix `B` (`(Bx)_e = x_i - x_j`), conductances `g = D / L >= 0`,
Laplacian `L(g) = B^T diag(g) B`, flux `J = diag(g) B x`.

- **Hydraulic:** `L(g) P = s`. `P` is a potential, nothing accumulates, `sum(s) = 0` is
  required. The null vector `1` is removed by solving `(L + 11^T/n) P = s`, which fixes
  `mean(P) = 0`. **[tested]**
- **Dynamic:** `dx/dt = u - Lam x - L(g) x`. `x` is an accumulating amount, the leak `Lam`
  makes the operator nonsingular, and sources need not balance.

The dynamic form is used. One implicit Euler step solves `(I + dt(Lam + L)) x' = x + dt u`,
whose matrix is a symmetric M-matrix: stable for any `dt` and stiffness, positivity
preserving, and with exact discrete balance. **[tested]** For `Lam -> 0` and `dt -> inf` it
becomes the hydraulic problem. In the models `L_ij = 1`: a length only rescales `D` and `K`.

## 2. Conductance update

`dD/dt = alpha F(|J|) - beta (D - D_min)`. For frozen `F`:
`D' = D_min + (D - D_min) e^{-beta dt} + alpha F dt phi1(beta dt)`, `phi1(z) = (1 - e^{-z})/z`,
which includes `beta -> 0`. **[tested]** For the coupled system the split step is first order
(measured order 0.85-1.2 against a reference solver at 1e-11). **[tested]**

Bounds without clipping: if `0 <= F <= 1`, then `D` stays in `[D_min, D_min + alpha/beta]`.
**[tested]** With `F = |J|` the law is unbounded, but in a network with bounded sources
the flux through one edge cannot exceed the total inflow plus stored amount, so `D` is still bounded.

## 3. What the structure can and cannot store

**(a) Without flux the structure forgets at exactly `beta`.** If `J = 0`, `D - D_min` decays as
`e^{-beta t}`. **[tested]** An edge is then a leaky integrator of a nonlinear feature of the
input: its retention is that of any leaky state with the same rate. "Structural" memory has
no intrinsic persistence.

**(b) Nodes cannot extend memory either.** For any `g >= 0` the free node dynamics contract at
least as fast as `min(Lam)`, because `L(g)` is positive semidefinite. With a uniform leak,
`sum(x)` decays at exactly that rate, whatever the conductances. Adaptation redistributes
content among nodes; it cannot retain it.

**(c) The conductances are blind to global sign.** `F` depends on `|J|`, so with no encoder
bias `D[u] = D[-u]` while `x[u] = -x[-u]`. **[tested]** One edge can store only how *different*
its two nodes were, not the sign of the difference.

**(d) Passive transport cannot invert.** `(I + Lam + L)^{-1} >= 0` elementwise: raising a drive
raises every node, for every `D`. Conductances modulate the magnitude of a response, never
its sign. Signed associations need differential (dual-rail) coding.

**(e) Exception: a latch under sustained drive.** With `F = J^2/(K^2 + J^2)` and a constant
potential drop `Delta`, `dD/dt = 0` has the roots `D = 0` and
`D = [A +- sqrt(A^2 - 4K^2/Delta^2)]/2`, `A = alpha/beta`. The edge is bistable iff
`A Delta > 2K`. **[tested]** This memory is persistent, one bit per edge, and lasts only
while the drive lasts. It is the ordinary positive-feedback latch.

## 4. Equivalence with fast weights and Hebbian plasticity

Given `D(t)`, the node equation is a linear recurrent network with a time-varying weight
matrix `W(t) = -L(D(t))/L`. An adaptive transport network is therefore a **fast-weight
recurrent network** with three constraints: `W` symmetric, off-diagonals nonnegative, and
zero row sums.

The learning rule is also known. With quadratic reinforcement,

    F = J^2 = g^2 (x_i - x_j)^2 = g^2 (x_i^2 + x_j^2 - 2 x_i x_j),

that is, an anti-Hebbian product plus two single-node terms. If the nodes carry +-1 signals
the single-node terms are constants. Take rails `k` and `-k` for each key component, joined
to a value node held at `v` while writing. To first order in `alpha`,

    D+_i - D-_i = -4 alpha D0^2 sum_p k_i^p v^p,

and a query `q` with the value node free gives

    x_v ∝ sum_i (D+_i - D-_i) q_i ∝ - sum_p v^p (k^p . q),

the Hebbian (correlation-matrix) memory up to a sign. **[tested]**: a hand-built network
with no training reproduces it with correlation 0.9957, 0.99999932 and 0.99999999993 for
`alpha` = 1e-1, 1e-2, 1e-3; the largest absolute error falls in proportion to `alpha`
(1.17, 0.108, 0.0064 for 1e-2, 1e-3, 1e-4).

Consequences:
1. Physarum adaptation **can** store new associations during inference: it contains Hebbian
   memory as a limit. It is not a new memory mechanism.
2. It needs two edges per stored coefficient (dual rail), where a signed matrix needs one.
3. A query drives flux and therefore rewrites `D`; there is no write gate. In the trained
   networks this disturbance turned out to be small (results, section 4).
4. Recall is divided by `1 + lam + sum(g)`, so strong storage loads its own readout.

## 5. Cost

Per step with N nodes and E edges: `O(N^3)` for the dense solve (`O(E)` updates), against
`O(h^2)` for a GRU, Hebbian or fast-weight step. State: `N + E` numbers.
