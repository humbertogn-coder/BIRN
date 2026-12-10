"""Compartment reactor networks: balances, simulation and conservation diagnostics.

State and units
---------------
The ODE state is the **amount** array ``n`` of shape ``(N, m)`` (compartments x species).
Volumes ``V_i > 0`` are fixed, so ``c_i = n_i / V_i``. For compartment ``i``::

    dn_i/dt = V_i S r(c_i; k_i)                               (reaction)
            + sum over membranes/edges of signed fluxes       (transport)
            + F_i c_in,i - F_i c_i                            (throughflow, F_in = F_out = F_i)

``r`` is a volumetric rate, fluxes are amounts per time, ``F_i`` is a volumetric flow.
Equal inlet and outlet flow keeps each volume constant (constant-volume CSTR). With
``N = 1``, no edges and no throughflow, the network is a batch reactor.

Parameters
----------
The numerical core receives **physical, already constrained** parameters
(:class:`NetworkParameters`). Mapping from unconstrained trainable values (e.g. with
:func:`birn.kinetics.positive`) is the caller's responsibility, which keeps the balances
independent of the optimization parameterization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from birn.kinetics import mass_action_rates
from birn.solvers import SolverConfig, solve
from birn.stoichiometry import ReactionNetwork
from birn.topology import validate_edges
from birn.transport import directed_transport, passive_exchange

__all__ = [
    "AccountingState",
    "CompartmentNetwork",
    "NetworkParameters",
    "RHSTerms",
    "Trajectory",
    "batch_reactor",
    "conservation_residual",
    "cstr",
    "make_accounting_vector_field",
    "make_vector_field",
    "moiety_totals",
    "rhs_terms",
    "simulate",
    "species_balance_residual",
]


class NetworkParameters(NamedTuple):
    """Physical parameters of a :class:`CompartmentNetwork` (a JAX pytree).

    Attributes
    ----------
    rate_constants:
        ``(R,)`` shared by all compartments or ``(N, R)`` per compartment; nonnegative.
    passive_conductance:
        Broadcastable to ``(E_passive, m)``; nonnegative. Required iff passive edges exist.
    directed_conductance:
        Broadcastable to ``(E_directed, m)``; nonnegative. Required iff directed edges exist.
    flow_rate:
        ``(N,)`` volumetric throughflow ``F_i >= 0``. Required iff ``throughflow=True``.
    feed_concentration:
        Broadcastable to ``(N, m)``; nonnegative. Required iff ``throughflow=True``.
    """

    rate_constants: jax.Array
    passive_conductance: jax.Array | None = None
    directed_conductance: jax.Array | None = None
    flow_rate: jax.Array | None = None
    feed_concentration: jax.Array | None = None


class RHSTerms(NamedTuple):
    """Separate contributions to ``dn/dt`` (all ``(N, m)`` except ``rates``: ``(N, R)``)."""

    rates: jax.Array
    reaction: jax.Array
    transport: jax.Array
    inflow: jax.Array
    outflow: jax.Array


class AccountingState(NamedTuple):
    """Augmented state with cumulative counters used to close the species balances.

    ``reaction_extent[i, l]`` is the cumulative extent (amount) of reaction ``l`` in
    compartment ``i``; ``cumulative_inflow`` / ``cumulative_outflow`` are cumulative
    amounts fed / withdrawn per compartment and species.
    """

    amounts: jax.Array
    reaction_extent: jax.Array
    cumulative_inflow: jax.Array
    cumulative_outflow: jax.Array


class Trajectory(NamedTuple):
    """Simulation output at the requested times (leading axis = time)."""

    ts: jax.Array
    amounts: jax.Array
    concentrations: jax.Array
    num_steps: jax.Array
    success: jax.Array
    reaction_extent: jax.Array | None = None
    cumulative_inflow: jax.Array | None = None
    cumulative_outflow: jax.Array | None = None


def _validate_volumes(volumes: object, n_compartments: int) -> np.ndarray:
    v = np.asarray(volumes, dtype=float)
    if v.ndim == 0:
        v = np.full(n_compartments, float(v))
    if v.shape != (n_compartments,):
        raise ValueError(f"volumes must be a scalar or shape ({n_compartments},), got {v.shape}.")
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("All volumes must be finite and strictly positive.")
    v = v.copy()
    v.setflags(write=False)
    return v


@dataclass(frozen=True, eq=False)
class CompartmentNetwork:
    """Static structure of a network of well-mixed compartments sharing one chemistry.

    Parameters
    ----------
    reactions:
        Reaction network evaluated in every compartment (rate constants may differ).
    n_compartments:
        Number of compartments ``N``.
    volumes:
        Scalar or ``(N,)`` positive volumes (fixed in Phase 1).
    passive_edges:
        Undirected membranes ``(E_p, 2)``; see :mod:`birn.topology`.
    directed_edges:
        One-way transport edges ``(E_d, 2)``, ordered ``(source, target)``.
    throughflow:
        Whether compartments have external feed/withdrawal (``F_in = F_out``).
    """

    reactions: ReactionNetwork
    n_compartments: int = 1
    volumes: object = 1.0
    passive_edges: object = None
    directed_edges: object = None
    throughflow: bool = False

    def __post_init__(self) -> None:
        n = int(self.n_compartments)
        if n < 1:
            raise ValueError("n_compartments must be >= 1.")
        object.__setattr__(self, "n_compartments", n)
        object.__setattr__(self, "volumes", _validate_volumes(self.volumes, n))
        object.__setattr__(
            self, "passive_edges", validate_edges(self.passive_edges, n, directed=False)
        )
        object.__setattr__(
            self, "directed_edges", validate_edges(self.directed_edges, n, directed=True)
        )
        object.__setattr__(self, "throughflow", bool(self.throughflow))

    @property
    def n_species(self) -> int:
        return self.reactions.n_species

    @property
    def n_reactions(self) -> int:
        return self.reactions.n_reactions

    @property
    def state_shape(self) -> tuple[int, int]:
        return (self.n_compartments, self.n_species)

    def to_concentrations(self, amounts: jax.Array) -> jax.Array:
        return amounts / jnp.asarray(self.volumes, dtype=amounts.dtype)[:, None]

    def to_amounts(self, concentrations: jax.Array) -> jax.Array:
        return concentrations * jnp.asarray(self.volumes, dtype=concentrations.dtype)[:, None]

    def check_parameters(self, params: NetworkParameters) -> None:
        """Validate parameter shapes and presence against the structure (trace-safe)."""
        n, m, r = self.n_compartments, self.n_species, self.n_reactions
        k_shape = jnp.shape(params.rate_constants)
        if k_shape not in {(r,), (n, r)}:
            raise ValueError(f"rate_constants must have shape ({r},) or ({n}, {r}), got {k_shape}.")
        checks = (
            ("passive_conductance", self.passive_edges.shape[0], params.passive_conductance),
            ("directed_conductance", self.directed_edges.shape[0], params.directed_conductance),
        )
        for name, n_edges, value in checks:
            if n_edges and value is None:
                raise ValueError(f"{name} is required: the network has {n_edges} such edges.")
            if not n_edges and value is not None:
                raise ValueError(f"{name} was given but the network has no such edges.")
            if value is not None:
                _require_broadcastable(name, value, (n_edges, m))
        if self.throughflow:
            if params.flow_rate is None or params.feed_concentration is None:
                raise ValueError("throughflow=True requires flow_rate and feed_concentration.")
            _require_broadcastable("flow_rate", params.flow_rate, (n,))
            _require_broadcastable("feed_concentration", params.feed_concentration, (n, m))
        elif params.flow_rate is not None or params.feed_concentration is not None:
            raise ValueError("flow_rate/feed_concentration given but throughflow=False.")


def _require_broadcastable(name: str, value: object, shape: tuple[int, ...]) -> None:
    value_shape = jnp.shape(value)
    try:
        result = np.broadcast_shapes(value_shape, shape)
    except ValueError:
        result = None
    if result != shape:
        raise ValueError(f"{name} with shape {value_shape} is not broadcastable to {shape}.")


def batch_reactor(reactions: ReactionNetwork, volume: float = 1.0) -> CompartmentNetwork:
    """Single closed, well-mixed compartment."""
    return CompartmentNetwork(reactions, n_compartments=1, volumes=volume)


def cstr(reactions: ReactionNetwork, volume: float = 1.0) -> CompartmentNetwork:
    """Single constant-volume CSTR (requires ``flow_rate`` and ``feed_concentration``)."""
    return CompartmentNetwork(reactions, n_compartments=1, volumes=volume, throughflow=True)


def rhs_terms(
    network: CompartmentNetwork, t: jax.Array, amounts: jax.Array, params: NetworkParameters
) -> RHSTerms:
    """All contributions to ``dn/dt`` at state ``amounts``."""
    del t  # autonomous in Phase 1 (time-dependent inputs arrive in Phase 2)
    dtype = amounts.dtype
    volumes = jnp.asarray(network.volumes, dtype=dtype)[:, None]
    c = amounts / volumes
    stoich = jnp.asarray(network.reactions.stoichiometric_matrix, dtype=dtype)
    rates = mass_action_rates(c, params.rate_constants, network.reactions.reactant_orders)
    rates = jnp.broadcast_to(rates, (network.n_compartments, network.n_reactions))
    reaction = volumes * (rates @ stoich.T)
    transport = jnp.zeros_like(amounts)
    if network.passive_edges.shape[0]:
        transport = transport + passive_exchange(
            c, network.passive_edges, params.passive_conductance
        )
    if network.directed_edges.shape[0]:
        transport = transport + directed_transport(
            c, network.directed_edges, params.directed_conductance
        )
    if network.throughflow:
        flow = jnp.broadcast_to(
            jnp.asarray(params.flow_rate, dtype=dtype), (network.n_compartments,)
        )
        feed = jnp.broadcast_to(jnp.asarray(params.feed_concentration, dtype=dtype), amounts.shape)
        inflow = flow[:, None] * feed
        outflow = flow[:, None] * c
    else:
        inflow = jnp.zeros_like(amounts)
        outflow = jnp.zeros_like(amounts)
    return RHSTerms(rates, reaction, transport, inflow, outflow)


def make_vector_field(network: CompartmentNetwork):
    """Return ``f(t, amounts, params) -> d amounts / dt`` for use with any ODE solver."""

    def vector_field(t, amounts, params: NetworkParameters):
        terms = rhs_terms(network, t, amounts, params)
        return terms.reaction + terms.transport + terms.inflow - terms.outflow

    return vector_field


def make_accounting_vector_field(network: CompartmentNetwork):
    """Vector field on :class:`AccountingState` (amounts plus cumulative counters)."""

    def vector_field(t, state: AccountingState, params: NetworkParameters):
        terms = rhs_terms(network, t, state.amounts, params)
        volumes = jnp.asarray(network.volumes, dtype=state.amounts.dtype)[:, None]
        return AccountingState(
            amounts=terms.reaction + terms.transport + terms.inflow - terms.outflow,
            reaction_extent=volumes * terms.rates,
            cumulative_inflow=terms.inflow,
            cumulative_outflow=terms.outflow,
        )

    return vector_field


def simulate(
    network: CompartmentNetwork,
    params: NetworkParameters,
    initial_concentrations: jax.Array,
    ts: jax.Array,
    solver: SolverConfig | None = None,
    *,
    track_exchange: bool = False,
) -> Trajectory:
    """Integrate the network from ``initial_concentrations`` and save at ``ts``.

    ``initial_concentrations`` must be broadcastable to ``(N, m)``. With
    ``track_exchange=True`` the trajectory also contains reaction extents and cumulative
    inflow/outflow, which allow :func:`species_balance_residual` to close the balances.
    """
    network.check_parameters(params)
    c0 = jnp.broadcast_to(jnp.asarray(initial_concentrations, dtype=float), network.state_shape)
    n0 = network.to_amounts(c0)
    if track_exchange:
        y0 = AccountingState(
            amounts=n0,
            reaction_extent=jnp.zeros((network.n_compartments, network.n_reactions), n0.dtype),
            cumulative_inflow=jnp.zeros_like(n0),
            cumulative_outflow=jnp.zeros_like(n0),
        )
        result = solve(make_accounting_vector_field(network), y0, ts, params, solver)
        ys = result.ys
        amounts = ys.amounts
        extras = dict(
            reaction_extent=ys.reaction_extent,
            cumulative_inflow=ys.cumulative_inflow,
            cumulative_outflow=ys.cumulative_outflow,
        )
    else:
        result = solve(make_vector_field(network), n0, ts, params, solver)
        amounts = result.ys
        extras = {}
    volumes = jnp.asarray(network.volumes, dtype=amounts.dtype)[:, None]
    return Trajectory(
        ts=result.ts,
        amounts=amounts,
        concentrations=amounts / volumes,
        num_steps=result.num_steps,
        success=result.success,
        **extras,
    )


# ---------------------------------------------------------------------- diagnostics
def moiety_totals(amounts: jax.Array, weights: jax.Array) -> jax.Array:
    """Network-wide totals ``sum_i w @ n_i`` for each weight row; shape ``(..., k)``."""
    w = jnp.atleast_2d(jnp.asarray(weights, dtype=amounts.dtype))
    return jnp.sum(amounts, axis=-2) @ w.T


def conservation_residual(trajectory: Trajectory, weights: jax.Array) -> jax.Array:
    """Max absolute drift of the moiety totals over the trajectory (closed systems)."""
    totals = moiety_totals(trajectory.amounts, weights)
    return jnp.max(jnp.abs(totals - totals[0]))


def species_balance_residual(trajectory: Trajectory, network: CompartmentNetwork) -> jax.Array:
    """Max absolute error of the network-wide species balance (open or closed systems).

    Checks, for every species and output time::

        sum_i [n_i(t) - n_i(0)] = S @ sum_i xi_i(t) + sum_i [In_i(t) - Out_i(t)]

    where ``xi`` are reaction extents. Transport cancels in the sum over compartments.
    Requires ``simulate(..., track_exchange=True)``.
    """
    if trajectory.reaction_extent is None:
        raise ValueError("Run simulate(..., track_exchange=True) to obtain the counters.")
    stoich = jnp.asarray(network.reactions.stoichiometric_matrix, dtype=trajectory.amounts.dtype)
    change = jnp.sum(trajectory.amounts - trajectory.amounts[0], axis=-2)
    produced = jnp.sum(trajectory.reaction_extent, axis=-2) @ stoich.T
    exchanged = jnp.sum(trajectory.cumulative_inflow - trajectory.cumulative_outflow, axis=-2)
    return jnp.max(jnp.abs(change - produced - exchanged))
