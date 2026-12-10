"""Predeclared numerical tolerances (master spec §11), fixed before running the tests.

Changing any value requires a recorded numerical justification in docs/DECISIONS.md.
"""

from birn import SolverConfig

# Analytic reference solutions, float64, normalized fixtures.
ANALYTIC_ATOL = 1e-7
ANALYTIC_RTOL = 1e-5

# Linear invariants (closed-system moiety totals, open-system species balances).
CONSERVATION_ATOL = 1e-8
# Runge–Kutta methods preserve linear invariants exactly in exact arithmetic, so the drift
# must stay at round-off level even with coarse steps: ~1e-16 per step x O(1e2) steps.
ROUNDOFF_INVARIANT_ATOL = 1e-12

# Gradients: autodiff vs central finite differences of the *same discrete map* (h = 1e-6),
# and autodiff vs analytic or fine-step reference sensitivities.
GRADIENT_RTOL = 1e-6
GRADIENT_ATOL = 1e-9
FD_STEP = 1e-6

# Smallest acceptable concentration for accurate solves of nonnegative systems.
NEGATIVITY_ATOL = 1e-10

# Reference solver settings for accuracy tests.
TIGHT = SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)

# --- BIRN-Plant exact primitives (declared 2026-12-10 before the first test run; D-0036) ---
# Closed-form transitions against analytic references, float64, moderate-scale fixtures.
PLANT_EXACT_ATOL = 1e-9
PLANT_EXACT_RTOL = 1e-7
# Algebraic routing (mixer, splitter, separator): species balances at round-off level.
PLANT_ROUTING_ATOL = 1e-12
# Exact transition against a tight adaptive solve of the same equations (limited by TIGHT).
PLANT_SOLVER_ATOL = 1e-8
