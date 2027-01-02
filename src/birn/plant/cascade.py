"""Tanks in series: exact zero-order-hold transition and residence-time distribution.

For ``N`` inert mixed tanks in series with stage rates ``a_k = Q / V_k``,

    dc_1/dt = a_1 (u - c_1),      dc_k/dt = a_k (c_{k-1} - c_k),   k = 2..N,

that is ``dx/dt = A x + B u`` with ``A`` lower bidiagonal. With the input held constant over
a step, ``x_next = A_d x + B_d u`` exactly, where ``A_d = expm(A dt)`` and
``B_d = int_0^dt expm(A s) B ds``. Both blocks come from one exponential of the augmented
matrix ``[[A, B], [0, 0]] dt``, so no inverse of ``A`` is formed.

A finite cascade is a gamma (Erlang) filter, **not** plug flow: with identical stages and
total mean residence time ``T`` the outlet residence-time density has mean ``T`` and
variance ``T^2 / N``. It is the continuous-time gamma memory of de Vries and Principe.

A sequential pass of independent exact single-tank updates (each using the upstream state
frozen at the start of the step) is not this transition; it is an operator-splitting
approximation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import expm
from jax.scipy.special import gammainc, gammaln, xlogy

__all__ = [
    "cascade_matrices",
    "cascade_rollout",
    "cascade_transition",
    "erlang_rtd",
    "erlang_step_response",
    "gamma_memory_rollout",
    "tanks_in_series_rates",
]


def tanks_in_series_rates(n_tanks: int, total_time: jax.Array) -> jax.Array:
    """Identical stage rates ``a = N / T`` for a total mean residence time ``T > 0``."""
    if isinstance(n_tanks, bool) or not isinstance(n_tanks, (int, np.integer)) or n_tanks < 1:
        raise ValueError("n_tanks must be a positive integer")
    if not isinstance(total_time, jax.core.Tracer) and not (
        np.isfinite(total_time) and np.asarray(total_time) > 0.0
    ):
        raise ValueError("total_time must be finite and positive")
    return jnp.full((int(n_tanks),), n_tanks / jnp.asarray(total_time))


def _check_rates(rates: jax.Array) -> jax.Array:
    rates = jnp.asarray(rates)
    if rates.ndim != 1 or rates.shape[0] < 1:
        raise ValueError("rates must have shape (N,) with N >= 1")
    if not isinstance(rates, jax.core.Tracer):
        concrete = np.asarray(rates)
        if not np.all(np.isfinite(concrete)) or np.any(concrete < 0.0):
            raise ValueError("rates must be finite and nonnegative")
    return rates


def cascade_matrices(rates: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Continuous-time ``(A, B)`` of the cascade: ``A[k, k] = -a_k``, ``A[k, k-1] = a_k``."""
    rates = _check_rates(rates)
    a = -jnp.diag(rates) + jnp.diag(rates[1:], k=-1)
    b = jnp.zeros_like(rates).at[0].set(rates[0])
    return a, b


def cascade_transition(rates: jax.Array, dt: jax.Array | float) -> tuple[jax.Array, jax.Array]:
    """Exact zero-order-hold ``(A_d, B_d)`` for a step ``dt > 0``.

    ``[A_d | B_d]`` is entrywise nonnegative with unit row sums (every new state is a convex
    combination of the old states and the inlet), up to round-off.
    """
    if not isinstance(dt, jax.core.Tracer) and not (np.isfinite(dt) and np.asarray(dt) > 0.0):
        raise ValueError("dt must be finite and positive")
    a, b = cascade_matrices(rates)
    n = a.shape[0]
    augmented = jnp.zeros((n + 1, n + 1), dtype=a.dtype)
    augmented = augmented.at[:n, :n].set(a).at[:n, n].set(b)
    transition = expm(augmented * dt)
    return transition[:n, :n], transition[:n, n]


def cascade_rollout(
    inputs: jax.Array,
    rates: jax.Array,
    dt: jax.Array | float = 1.0,
    state0: jax.Array | None = None,
) -> jax.Array:
    """States of the cascade at the end of every interval, shape ``(T, N)``.

    ``inputs`` has shape ``(T,)`` and is held constant over each interval of length ``dt``
    (regular grid; one matrix exponential per call). Row ``j`` depends on ``inputs[0..j]``.
    """
    inputs = jnp.asarray(inputs)
    if inputs.ndim != 1:
        raise ValueError("inputs must have shape (T,)")
    a_d, b_d = cascade_transition(rates, dt)
    if state0 is None:
        state0 = jnp.zeros(a_d.shape[0], dtype=a_d.dtype)

    def body(state, u):
        state = a_d @ state + b_d * u
        return state, state

    _, states = jax.lax.scan(body, jnp.asarray(state0, dtype=a_d.dtype), inputs)
    return states


def erlang_rtd(t: jax.Array, n_tanks: int, rate: jax.Array) -> jax.Array:
    """Outlet residence-time density of ``N`` identical tanks, ``a^N t^(N-1) e^(-a t) / (N-1)!``.

    Evaluated in log space. Zero for ``t < 0``.
    """
    t = jnp.asarray(t)
    rate = jnp.asarray(rate)
    safe_t = jnp.where(t >= 0.0, t, 0.0)
    log_density = (
        n_tanks * jnp.log(rate) + xlogy(n_tanks - 1.0, safe_t) - rate * safe_t - gammaln(n_tanks)
    )
    return jnp.where(t >= 0.0, jnp.exp(log_density), 0.0)


def erlang_step_response(t: jax.Array, stage: jax.Array, rate: jax.Array) -> jax.Array:
    """Response of stage ``stage`` (1-based) to a unit step from rest: ``P(stage, a t)``.

    ``P`` is the regularized lower incomplete gamma function; identical stage rates.
    """
    t = jnp.asarray(t)
    return jnp.where(t > 0.0, gammainc(jnp.asarray(stage, dtype=t.dtype), rate * t), 0.0)


def gamma_memory_rollout(inputs: jax.Array, mu: jax.Array, n_taps: int) -> jax.Array:
    """Discrete-time gamma memory (de Vries and Principe): taps ``x_0 .. x_{K-1}``.

    ``x_0[j] = u[j]`` and ``x_k[j] = (1 - mu) x_k[j-1] + mu x_{k-1}[j-1]`` for ``k >= 1``, from
    rest, with ``0 < mu <= 1``. ``mu = 1`` is the tapped delay line (``x_k[j] = u[j - k]``);
    smaller ``mu`` trades resolution for depth (mean delay of tap ``k`` is ``k / mu``). This
    is the discrete-time counterpart of tanks in series and serves as a control for them.
    Returns shape ``(T, K)``; row ``j`` depends on ``inputs[0..j]`` only.
    """
    inputs = jnp.asarray(inputs)
    if inputs.ndim != 1:
        raise ValueError("inputs must have shape (T,)")
    if isinstance(n_taps, bool) or not isinstance(n_taps, (int, np.integer)) or n_taps < 1:
        raise ValueError("n_taps must be a positive integer")
    if not isinstance(mu, jax.core.Tracer) and not (0.0 < np.asarray(mu) <= 1.0):
        raise ValueError("mu must lie in (0, 1]")
    mu = jnp.asarray(mu, dtype=inputs.dtype)

    def body(previous, u):
        # previous = (x_0 .. x_{K-1}) at time j-1; build the taps at time j.
        shifted = jnp.concatenate([jnp.reshape(u, (1,)), previous[:-1]])
        deeper = (1.0 - mu) * previous[1:] + mu * previous[:-1]
        current = jnp.concatenate([shifted[:1], deeper])
        return current, current

    _, taps = jax.lax.scan(body, jnp.zeros(int(n_taps), dtype=inputs.dtype), inputs)
    return taps
