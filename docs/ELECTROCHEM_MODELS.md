# electrochem-v1 — model definitions

Code: `birn.electrochem`. **[tested]** = checked in `tests/test_electrochem.py`. Diagrams:
`benchmarks/electrochem/architecture.py`. Time in hours, voltage in V.

**Charge balance.** `u = -I / Q0` (1/h, positive on discharge); `x` = trapezoid integral of `u`;
`n = n0 (1 - x)`, `n0 = 3.6 Q0 / F`. `x` equals the measured charge over nominal capacity
**[tested]**. `z = 1 - x` is a nominal coordinate, not a measured state of charge; in this data
delivered charge is 0.85-1.01 of nominal in the training and validation traces.

**Metadata.** `m = (1, a, p)`, `a = (cycle - 20)/230`, `p` = charge C-rate and indicators of design
groups G2, G3, G4. Drivers for inventory and interactions: `d = (m, a G2, a G3, a G4)`, nine numbers.

**E0.** `V = c . phi(z, a, p) - eta - rho u`, `eta = (2RT/F) asinh(u / 2u0)`, `T` = 298.15 K
(assumed), `phi = (m, z, z^2, z^3, (0.25 - z)+^2, (0.12 - z)+^2, a x, a x^2)`, 13 coefficients.

**Inventory (E1, E2, H1).** `q = exp(w . d)`, nine trainable weights, `z = 1 - x/q`; reactor clocks
use `dt/q`. `q` is an effective capacity ratio learned from protocol and age. E2 adds a
logarithmic depletion term with a smooth floor.

**Reactor states** (dimensionless, reset for each trace, zero-order-hold feed):

| | Balance | Step | Trainable |
|---|---|---|---|
| B | `db/dh = -k u b`, `b(0) = 1` | exact `exp(-k x)` | 3 k in [0.05, 20] |
| C | `dC/dh = (u - C)/tau`, `C(0) = 0` | exact exponential | 3 tau in [0.005, 1] h |
| S | `dC_j/dh = (C_{j-1} - C_j)/tau`, 3 tanks | exact (nilpotent chain), or the pilot's backward Euler in H_fixed and S_fixed | 1 tau |
| P | as S with N = 4, 8, 16 and `tau = tau_tot / N` | exact; taps at 1/4, 1/2 and the outlet | tau_tot in [0.015, 3] h |

The feed `u / (1 1/h)` is the dimensionless inlet. States agree with a reference ODE solver to 1e-9,
stay positive, satisfy the integral balance, and the implicit step converges at first order
**[tested]**. Halving the step with interpolated current changes C by 2e-5, exact S by 4e-7 and
implicit S by 6e-3 at most.

**Plug-flow limit.** The outlet front sharpens with N **[tested]**, but its largest pointwise change
does not vanish (0.11, 0.10, 0.09 for 4-8, 8-16, 16-32), as expected when a smooth front tends to a
step. Validation error is insensitive to N (38.7, 38.9, 38.8 mV).

**Head and training.** Ridge with equal weight per trace and free intercept, solved in closed form
inside the loss; bounded rates by Adam. Neural controls receive `(a, p, t, x, u)`.

**Why reactor states cannot add much here.** At constant `u`, `x = u t` and each state is an
elementary function of `t`: `exp(-k u t)`, `u (1 - exp(-t/tau))`, or a gamma distribution
function of `t/tau`. The reactor bank is then one more basis for functions of time. It carries no
information that `x` and the metadata lack.

**Capacity model.** `q_n` = capacity / window scale. Three tanks (1, 4, 12 cycles), three in series
(4 cycles each), all starting at the first value, and a batch inventory `db/dn = -k q b` from one.
Seven states, last value and protocol enter a ridge head for the change over 25 cycles.
The time constants are in cycles and are empirical.
