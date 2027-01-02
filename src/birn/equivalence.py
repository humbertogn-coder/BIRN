"""Equivalence between equal-volume compartment networks and monolithic reaction networks.

With equal volumes ``V``, a closed compartment network is *exactly* a single well-mixed
reaction network over the species copies ``s@i`` (species ``s`` in compartment ``i``):

* each reaction ``l`` of compartment ``i`` becomes the same reaction on the copies ``@i``
  with rate constant ``k_il``;
* a passive membrane ``(i, j)`` with conductance ``g_s`` becomes the reversible pair
  ``s@i -> s@j`` and ``s@j -> s@i``, both first order with rate constant ``g_s / V``;
* a directed edge ``i -> j`` becomes ``s@i -> s@j`` with rate constant ``g_s / V``.

Compartmentalization is therefore a *structural prior* on a larger reaction network (block
locality of the nonlinear steps, first-order coupling between copies), not a new class of
dynamics. :func:`to_monolithic` builds the equivalent network so that the claim can be
checked numerically (``tests/test_phase3.py``).
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from birn.reactors import CompartmentNetwork, NetworkParameters
from birn.stoichiometry import ReactionNetwork

__all__ = ["to_monolithic"]


def to_monolithic(
    network: CompartmentNetwork, params: NetworkParameters
) -> tuple[CompartmentNetwork, NetworkParameters]:
    """Return the single-compartment network equivalent to a closed equal-volume network.

    The state of the returned network is ``vec(c)`` in row-major order (compartment-major),
    i.e. species ``s@i`` sits at index ``i * m + s``.
    """
    if network.throughflow:
        raise NotImplementedError("Only closed networks are converted (no throughflow).")
    volumes = np.asarray(network.volumes)
    if not np.allclose(volumes, volumes[0]):
        raise ValueError("The equivalence requires equal compartment volumes.")
    volume = float(volumes[0])
    n, m = network.n_compartments, network.n_species
    names = [f"{s}@{i}" for i in range(n) for s in network.reactions.species]
    nu_r = network.reactions.reactant_orders
    nu_p = network.reactions.product_coefficients
    columns_r, columns_p, rates = [], [], []
    k = jnp.broadcast_to(jnp.asarray(params.rate_constants), (n, network.n_reactions))

    def copy_column(column, i):
        full = np.zeros(n * m, dtype=np.int64)
        full[i * m : (i + 1) * m] = column
        return full

    for i in range(n):
        for l in range(network.n_reactions):
            columns_r.append(copy_column(nu_r[:, l], i))
            columns_p.append(copy_column(nu_p[:, l], i))
            rates.append(k[i, l])

    def add_transfer(source, target, s, rate):
        reactant = np.zeros(n * m, dtype=np.int64)
        product = np.zeros(n * m, dtype=np.int64)
        reactant[source * m + s] = 1
        product[target * m + s] = 1
        columns_r.append(reactant)
        columns_p.append(product)
        rates.append(rate)

    if network.passive_edges.shape[0]:
        g = jnp.broadcast_to(
            jnp.asarray(params.passive_conductance), (network.passive_edges.shape[0], m)
        )
        for e, (i, j) in enumerate(network.passive_edges):
            for s in range(m):
                add_transfer(i, j, s, g[e, s] / volume)
                add_transfer(j, i, s, g[e, s] / volume)
    if network.directed_edges.shape[0]:
        g = jnp.broadcast_to(
            jnp.asarray(params.directed_conductance), (network.directed_edges.shape[0], m)
        )
        for e, (i, j) in enumerate(network.directed_edges):
            for s in range(m):
                add_transfer(i, j, s, g[e, s] / volume)

    reactions = ReactionNetwork(
        tuple(names), np.stack(columns_r, axis=1), np.stack(columns_p, axis=1)
    )
    monolithic = CompartmentNetwork(reactions, n_compartments=1, volumes=volume)
    return monolithic, NetworkParameters(rate_constants=jnp.stack(rates))
