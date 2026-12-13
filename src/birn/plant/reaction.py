"""Reversible bimolecular reaction in a mixed tank (nonlinear temporal interaction unit).

``A + B <-> P`` with mass-action rate ``r = kf A B - kr P`` in a tank with dilution rate
``a = 1 / tau_c`` fed with concentrations ``a_in`` and ``b_in`` (no product in the feed):

    dA/dt = a (a_in - A) - r,     dB/dt = a (b_in - B) - r,     dP/dt = -a P + r.

The two moieties ``A + P`` and ``B + P`` obey the inert-tank equation exactly
(``d(A + P)/dt = a (a_in - (A + P))``), which is used as a test. In the weak-reaction
quasi-steady regime ``P ~ kf a_in b_in / (a + kr)``: an approximate product of the two
feeds, not an exact multiplier.

To first order in ``kf`` (and with ``kr = 0``) the reactants are not depleted: ``A`` and ``B``
are the inert-tank responses to their feeds and ``dP/dt = -a P + kf A B``. With feeds held
constant over an interval this limit has a closed form (``weak_reaction_rollout``): the
product of the two *filtered* feeds, filtered once more. It differs from filtering the
product of the raw feeds unless the feeds vary slowly.

There is no closed-form transition for general inputs, so the unit is integrated interval
by interval with the project's adaptive solver (inputs held constant over each interval).
A failed solve yields NaN rather than a silently wrong state.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from birn.solvers import SolverConfig, solve

__all__ = ["reaction_cstr_field", "reaction_cstr_rollout", "weak_reaction_rollout"]


def reaction_cstr_field(t, state: jax.Array, args) -> jax.Array:
    """Right-hand side for ``R`` independent units; ``state`` has shape ``(R, 3)`` = (A, B, P)."""
    del t
    a_in, b_in, kf, kr, rate = args
    a, b, p = state[:, 0], state[:, 1], state[:, 2]
    r = kf * a * b - kr * p
    return jnp.stack([rate * (a_in - a) - r, rate * (b_in - b) - r, -rate * p + r], axis=1)


def reaction_cstr_rollout(
    a_in: jax.Array,
    b_in: jax.Array,
    kf: jax.Array,
    kr: jax.Array,
    rate: jax.Array,
    solver: SolverConfig,
    dt: float = 1.0,
    state0: jax.Array | None = None,
) -> jax.Array:
    """States ``(T, R, 3)`` at the end of every interval for feeds of shape ``(T, R)``.

    ``kf``, ``kr`` and ``rate`` have shape ``(R,)`` and must be nonnegative; feeds must be
    nonnegative for the concentrations to stay nonnegative.
    """
    a_in, b_in = jnp.asarray(a_in), jnp.asarray(b_in)
    if a_in.ndim != 2 or a_in.shape != b_in.shape:
        raise ValueError("a_in and b_in must share the shape (T, R)")
    n_units = a_in.shape[1]
    kf, kr, rate = (jnp.broadcast_to(jnp.asarray(v), (n_units,)) for v in (kf, kr, rate))
    ts = jnp.array([0.0, dt])
    if state0 is None:
        state0 = jnp.zeros((n_units, 3), dtype=a_in.dtype)

    def body(state, feeds):
        result = solve(reaction_cstr_field, state, ts, (feeds[0], feeds[1], kf, kr, rate), solver)
        state = jnp.where(result.success, result.ys[-1], jnp.nan)
        return state, state

    _, states = jax.lax.scan(body, jnp.asarray(state0), (a_in, b_in))
    return states


def weak_reaction_rollout(
    a_in: jax.Array, b_in: jax.Array, rate: jax.Array, dt: float = 1.0
) -> jax.Array:
    """Closed-form weak-reaction limit of the unit: returns ``P / kf`` of shape ``(T, R)``.

    Within an interval ``A(s) = a_in + (A_0 - a_in) e^{-a s}`` (same for ``B``), hence

        P(dt)/kf = f P_0/kf + a_in b_in (1 - f)/a
                   + (a_in dB + b_in dA) dt f + dA dB f (1 - f)/a,

    with ``f = e^{-a dt}``, ``dA = A_0 - a_in`` and ``dB = B_0 - b_in``. Requires ``rate > 0``.
    """
    a_in, b_in = jnp.asarray(a_in), jnp.asarray(b_in)
    if a_in.ndim != 2 or a_in.shape != b_in.shape:
        raise ValueError("a_in and b_in must share the shape (T, R)")
    rate = jnp.broadcast_to(jnp.asarray(rate), (a_in.shape[1],))
    decay = jnp.exp(-rate * dt)
    gain = -jnp.expm1(-rate * dt)

    def body(state, feeds):
        a, b, p = state
        fa, fb = feeds
        da, db = a - fa, b - fb
        p = (
            decay * p
            + fa * fb * gain / rate
            + (fa * db + fb * da) * dt * decay
            + da * db * decay * gain / rate
        )
        a, b = fa + da * decay, fb + db * decay
        return (a, b, p), p

    zeros = jnp.zeros(a_in.shape[1], dtype=a_in.dtype)
    _, products = jax.lax.scan(body, (zeros, zeros, zeros), (a_in, b_in))
    return products
