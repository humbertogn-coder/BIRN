"""ODE integration: transparent fixed-step RK4 and Diffrax adaptive solvers.

Both paths integrate ``dy/dt = f(t, y, args)`` for a pytree state ``y`` and return the
solution at the requested output times ``ts`` (``ts[0]`` is the initial time). Both are
differentiable with ``jax.grad`` (discretize-then-optimize).

* ``"rk4"`` — classical 4th-order Runge–Kutta with ``rk4_substeps`` equal steps inside every
  output interval. Deterministic cost; used for transparent tests and finite-difference
  gradient checks of the discrete map.
* ``"tsit5"``, ``"dopri5"`` — explicit adaptive Runge–Kutta (non-stiff), via Diffrax with a
  PID step-size controller.
* ``"kvaerno5"`` — implicit adaptive ESDIRK method (stiff problems), via Diffrax.

All Runge–Kutta methods preserve linear invariants of the vector field (such as total
moiety amounts in a closed network) up to floating-point round-off, independently of the
step size.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

__all__ = [
    "SolveResult",
    "SolverConfig",
    "integrate_diffrax",
    "integrate_rk4",
    "rk4_step",
    "solve",
]

VectorField = Callable[[jax.Array, Any, Any], Any]

_DIFFRAX_METHODS = {
    "tsit5": diffrax.Tsit5,
    "dopri5": diffrax.Dopri5,
    "kvaerno5": diffrax.Kvaerno5,
}
METHODS = ("rk4", *_DIFFRAX_METHODS)


@dataclass(frozen=True)
class SolverConfig:
    """Numerical integration settings.

    Attributes
    ----------
    method:
        One of ``"rk4"``, ``"tsit5"``, ``"dopri5"``, ``"kvaerno5"``.
    rtol, atol:
        Relative and absolute tolerances of the adaptive step-size controller.
    dt0:
        Initial step for adaptive methods (``None`` lets Diffrax choose).
    rk4_substeps:
        Number of equal RK4 steps per output interval.
    max_steps:
        Maximum number of adaptive steps before the solve is declared failed.
    throw:
        If ``True`` a failed adaptive solve raises an error; if ``False`` the result carries
        ``success = False`` and the trajectory must not be trusted.
    """

    method: str = "tsit5"
    rtol: float = 1e-8
    atol: float = 1e-10
    dt0: float | None = None
    rk4_substeps: int = 100
    max_steps: int = 100_000
    throw: bool = True

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown method {self.method!r}; choose from {METHODS}.")
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError("rtol and atol must be positive.")
        if self.rk4_substeps < 1 or self.max_steps < 1:
            raise ValueError("rk4_substeps and max_steps must be >= 1.")


class SolveResult(NamedTuple):
    """Solution at the output times.

    ``ys`` has the structure of the initial state with a leading time axis of length
    ``len(ts)``. ``num_steps`` counts accepted+rejected steps (adaptive) or fixed steps
    (RK4). ``success`` is a boolean scalar array.
    """

    ts: jax.Array
    ys: Any
    num_steps: jax.Array
    success: jax.Array


def _tree_axpy(a, x, y):
    return jax.tree_util.tree_map(lambda xi, yi: yi + a * xi, x, y)


def rk4_step(f: VectorField, t, y, dt, args):
    """One classical RK4 step for a pytree state."""
    k1 = f(t, y, args)
    k2 = f(t + 0.5 * dt, _tree_axpy(0.5 * dt, k1, y), args)
    k3 = f(t + 0.5 * dt, _tree_axpy(0.5 * dt, k2, y), args)
    k4 = f(t + dt, _tree_axpy(dt, k3, y), args)
    return jax.tree_util.tree_map(
        lambda yi, a, b, c, d: yi + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d), y, k1, k2, k3, k4
    )


def integrate_rk4(f: VectorField, y0, ts: jax.Array, args, substeps: int):
    """Fixed-step RK4 with ``substeps`` equal steps between consecutive output times."""

    def interval(y, bounds):
        t_start, t_end = bounds
        dt = (t_end - t_start) / substeps

        def body(i, state):
            return rk4_step(f, t_start + i * dt, state, dt, args)

        y_end = lax.fori_loop(0, substeps, body, y)
        return y_end, y_end

    _, ys = lax.scan(interval, y0, (ts[:-1], ts[1:]))
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b], axis=0), y0, ys)


def integrate_diffrax(f: VectorField, y0, ts: jax.Array, args, config: SolverConfig):
    """Adaptive Diffrax solve saving at ``ts``. Returns ``(ys, num_steps, success)``."""
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(f),
        _DIFFRAX_METHODS[config.method](),
        t0=ts[0],
        t1=ts[-1],
        dt0=config.dt0,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=diffrax.PIDController(rtol=config.rtol, atol=config.atol),
        max_steps=config.max_steps,
        throw=config.throw,
    )
    success = solution.result == diffrax.RESULTS.successful
    return solution.ys, solution.stats["num_steps"], success


def _validate_ts(ts) -> jax.Array:
    ts = jnp.asarray(ts, dtype=float)
    if ts.ndim != 1 or ts.shape[0] < 2:
        raise ValueError("ts must be a 1-D array with at least two output times.")
    try:
        concrete = np.asarray(ts)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return ts
    if not np.all(np.diff(concrete) > 0):
        raise ValueError("ts must be strictly increasing.")
    return ts


def solve(f: VectorField, y0, ts, args, config: SolverConfig | None = None) -> SolveResult:
    """Integrate ``f`` from ``ts[0]`` and return the state at every time in ``ts``."""
    config = config or SolverConfig()
    ts = _validate_ts(ts)
    if config.method == "rk4":
        ys = integrate_rk4(f, y0, ts, args, config.rk4_substeps)
        finite = jnp.all(
            jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(ys)])
        )
        num_steps = jnp.asarray(config.rk4_substeps * (ts.shape[0] - 1))
        return SolveResult(ts, ys, num_steps, finite)
    ys, num_steps, success = integrate_diffrax(f, y0, ts, args, config)
    return SolveResult(ts, ys, num_steps, success)
