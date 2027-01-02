"""Causal reactor states driven by the measured current (hours, dimensionless amounts)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

from birn.plant.units import cstr_step

__all__ = [
    "BOUNDS",
    "batch_states",
    "bounded",
    "cascade_states",
    "charge_transfer_loss",
    "parallel_states",
    "unbounded",
]

R, F, T = 8.314462618, 96485.33212, 298.15
BOUNDS = {
    "k": (0.05, 20.0),
    "tau": (0.005, 1.0),
    "tau_total": (0.015, 3.0),
    "u0": (0.01, 100.0),
    "rho": (1e-4, 0.2),
}


def bounded(raw, name):
    """Positive parameter, logistic in its logarithm between the declared bounds."""
    lo, hi = (jnp.log(jnp.asarray(b)) for b in BOUNDS[name])
    return jnp.exp(lo + (hi - lo) * jax.nn.sigmoid(raw))


def unbounded(value, name):
    lo, hi = (jnp.log(jnp.asarray(b)) for b in BOUNDS[name])
    s = (jnp.log(jnp.asarray(value)) - lo) / (hi - lo)
    return jnp.log(s) - jnp.log1p(-s)


def batch_states(x, k):
    """B. ``db/dh = -k u b``, ``b(0) = 1``: exact solution ``exp(-k x)``. (T,) -> (T, K)."""
    return jnp.exp(-x[:, None] * k)


def parallel_states(dt, feed, tau):
    """C. Parallel CSTRs from zero, exact exponential step for a feed held over the step."""

    def f(c, inp):
        h, a = inp
        c = cstr_step(c, a, h, 1.0 / tau)
        return c, c

    return jax.lax.scan(f, jnp.zeros_like(tau), (dt, feed))[1]


def cascade_states(dt, feed, tau, n, implicit=False):
    """S / P. ``n`` equal tanks in series from zero, residence time ``tau`` each.

    Exact step for a held feed: the deviations ``y_j = C_j - f`` obey a nilpotent chain, so
    ``y_j(h) = exp(-s) sum_{i<=j} y_i s^(j-i) / (j-i)!`` with ``s = h / tau``.
    ``implicit=True`` is the backward-Euler step of the supplied pilot.
    """
    lag = jnp.arange(n)[:, None] - jnp.arange(n)[None, :]
    low = lag >= 0
    lag = jnp.where(low, lag, 0)

    def exact(c, inp):
        h, a = inp
        s = h / tau
        safe = jnp.where(s > 0, s, 1.0)
        p = jnp.where(low, jnp.exp(lag * jnp.log(safe) - gammaln(lag + 1.0) - safe), 0.0)
        p = jnp.where(s > 0, p, jnp.eye(n))
        c = a + p @ (c - a)
        return c, c

    def euler(c, inp):
        h, a = inp
        s, inlet, out = h / tau, a, []
        for j in range(n):
            inlet = (c[j] + s * inlet) / (1 + s)
            out.append(inlet)
        c = jnp.stack(out)
        return c, c

    return jax.lax.scan(euler if implicit else exact, jnp.zeros(n), (dt, feed))[1]


def charge_transfer_loss(u, u0):
    """Symmetric one-electron Butler-Volmer overpotential (V), odd in ``u``."""
    return 2 * R * T / F * jnp.arcsinh(u / (2 * u0))
