"""Inter-compartment transport as amount fluxes.

Every flux is subtracted from one compartment and added to another exactly once, so the
total amount of each species summed over compartments is unchanged by transport
(algebraically, and to round-off numerically).

Passive symmetric exchange across an undirected membrane ``(i, j)``:

    J_ij,s = g_ij,s * (c_i,s - c_j,s)        dn_i -= J,  dn_j += J

Directed (one-way) transport along an edge ``i -> j``:

    J_(i->j),s = g_(i->j),s * c_i,s          dn_i -= J,  dn_j += J

Conductances ``g`` have units of volume per time and must be nonnegative for a physical
model. Transport moves solute only; compartment volumes are unchanged.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["directed_transport", "passive_exchange"]


def _broadcast_conductance(
    conductance: jax.Array, n_edges: int, n_species: int, dtype
) -> jax.Array:
    if conductance is None:
        raise ValueError("A conductance array is required for these edges.")
    g = jnp.asarray(conductance, dtype=dtype)
    try:
        return jnp.broadcast_to(g, (n_edges, n_species))
    except ValueError as error:
        raise ValueError(
            f"Conductance of shape {g.shape} is not broadcastable to ({n_edges}, {n_species})."
        ) from error


def passive_exchange(
    concentrations: jax.Array, edges: np.ndarray, conductance: jax.Array
) -> jax.Array:
    """Rate of change of amounts ``(N, m)`` due to passive membrane exchange."""
    c = jnp.asarray(concentrations)
    edges = np.asarray(edges)
    if edges.shape[0] == 0:
        return jnp.zeros_like(c)
    i, j = edges[:, 0], edges[:, 1]
    g = _broadcast_conductance(conductance, edges.shape[0], c.shape[-1], c.dtype)
    flux = g * (c[i] - c[j])
    return jnp.zeros_like(c).at[i].add(-flux).at[j].add(flux)


def directed_transport(
    concentrations: jax.Array, edges: np.ndarray, conductance: jax.Array
) -> jax.Array:
    """Rate of change of amounts ``(N, m)`` due to one-way transport ``source -> target``."""
    c = jnp.asarray(concentrations)
    edges = np.asarray(edges)
    if edges.shape[0] == 0:
        return jnp.zeros_like(c)
    source, target = edges[:, 0], edges[:, 1]
    g = _broadcast_conductance(conductance, edges.shape[0], c.shape[-1], c.dtype)
    flux = g * c[source]
    return jnp.zeros_like(c).at[source].add(-flux).at[target].add(flux)
