"""Rate laws and positive parameterizations.

Only elementary mass-action kinetics with fixed integer orders is implemented in Phase 1:

    r_l(c) = k_l * prod_s c_s ** nu_reactant[s, l]

Powers are evaluated with ``jax.lax.integer_pow`` over the (static) nonzero orders only.
This keeps derivatives finite at ``c = 0`` (``jnp.power(c, 0)`` has a NaN gradient at zero)
and gives finite, possibly negative, rates if an explicit solver slightly overshoots below
zero, instead of NaNs. States are never clipped here.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

__all__ = [
    "inverse_positive",
    "mass_action_rates",
    "positive",
]


def positive(raw: jax.Array, floor: float = 0.0) -> jax.Array:
    """Map an unconstrained parameter to ``floor + softplus(raw)``.

    The result is strictly greater than ``floor`` in exact arithmetic. In floating point it
    is ``>= floor``: for very negative ``raw`` (e.g. ``-50`` with ``floor = 1e-3`` in
    float64) ``softplus(raw)`` is below the spacing of ``floor`` and the sum rounds to
    ``floor`` exactly. With ``floor = 0`` the result stays > 0 until ``softplus`` underflows.
    """
    return floor + jax.nn.softplus(raw)


def inverse_positive(value: jax.Array, floor: float = 0.0) -> jax.Array:
    """Inverse of :func:`positive`; requires ``value > floor``.

    Uses ``softplus^{-1}(x) = x + log(-expm1(-x))``, which is stable for large ``x``.
    """
    x = jnp.asarray(value, dtype=float) - floor
    return x + jnp.log(-jnp.expm1(-x))


def mass_action_rates(
    concentrations: jax.Array, rate_constants: jax.Array, reactant_orders: np.ndarray
) -> jax.Array:
    """Volumetric mass-action rates.

    Parameters
    ----------
    concentrations:
        Array ``(..., m)``.
    rate_constants:
        Array broadcastable to ``(..., R)``; must be nonnegative for a physical model
        (use :func:`positive`). Not checked, so that the function can be traced.
    reactant_orders:
        Static NumPy integer array ``(m, R)``.

    Returns
    -------
    Array ``(..., R)`` of rates ``r_l``.
    """
    orders = np.asarray(reactant_orders)
    n_species, n_reactions = orders.shape
    c = jnp.asarray(concentrations)
    if c.shape[-1] != n_species:
        raise ValueError(f"Expected {n_species} species on the last axis, got {c.shape[-1]}.")
    batch_shape = c.shape[:-1]
    if n_reactions == 0:
        return jnp.zeros((*batch_shape, 0), dtype=c.dtype)
    k = jnp.asarray(rate_constants, dtype=c.dtype)
    if k.shape[-1:] != (n_reactions,):
        raise ValueError(f"rate_constants must end with {n_reactions} reactions, got {k.shape}.")
    monomials = []
    for l in range(n_reactions):
        term = jnp.ones(batch_shape, dtype=c.dtype)
        for s in np.flatnonzero(orders[:, l]):
            term = term * lax.integer_pow(c[..., s], int(orders[s, l]))
        monomials.append(term)
    return k * jnp.stack(monomials, axis=-1)
