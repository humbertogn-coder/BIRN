"""Flux-driven conductance adaptation ``dD/dt = alpha F(|J|) - beta (D - D_min)``."""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["REINFORCEMENT", "budget_normalise", "conductance_step", "phi1", "reinforcement"]

REINFORCEMENT = ("linear", "power", "saturating", "hill")


def reinforcement(kind: str, j: jax.Array, k=1.0, gamma=2.0) -> jax.Array:
    """``F(|J|)``. ``saturating`` and ``hill`` lie in [0, 1); the others are unbounded."""
    if kind == "hill" and gamma == 2.0:  # smooth at J = 0
        return j**2 / (k**2 + j**2)
    a = jnp.abs(j)
    if kind == "linear":
        return a
    if kind == "power":
        return j**2 if gamma == 2.0 else a**gamma
    if kind == "saturating":
        return a / (k + a)
    if kind == "hill":
        return a**gamma / (k**gamma + a**gamma)
    raise ValueError(f"unknown reinforcement {kind!r}")


def phi1(z: jax.Array) -> jax.Array:
    """``(1 - exp(-z)) / z`` with its limit 1 at ``z = 0`` (value and gradient)."""
    small = jnp.abs(z) < 1e-5
    safe = jnp.where(small, 1.0, z)
    return jnp.where(small, 1.0 - z / 2.0 + z**2 / 6.0, -jnp.expm1(-safe) / safe)


def conductance_step(d, f, alpha, beta, d_min=0.0, dt=1.0):
    """Exact update for ``F`` frozen during ``dt``; valid at ``beta = 0`` (``D + alpha F dt``).

    With ``0 <= F <= 1``, ``beta > 0`` and ``D`` in ``[d_min, d_min + alpha / beta]`` the result
    stays in that interval, so no clipping is needed.
    """
    return d_min + (d - d_min) * jnp.exp(-beta * dt) + alpha * f * dt * phi1(beta * dt)


def budget_normalise(d: jax.Array, budget: jax.Array) -> jax.Array:
    """Competitive variant: rescale so that the total conductance equals ``budget``."""
    return d * budget / jnp.sum(d)
