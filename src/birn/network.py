"""Trainable reactor-network models (Phase 2 functional core).

Two models share the same reaction-transport core (:mod:`birn.reactors`):

* :class:`StaticReactorModel` — closed (batch) network. A nonnegative input vector sets the
  initial concentration of one species in every compartment through a nonnegative linear
  encoder; the network is integrated to a fixed horizon and a linear readout maps the final
  concentrations to the outputs.
* :class:`SequenceReactorModel` — network of constant-volume CSTRs. The input of interval
  ``n`` sets the feed concentration of one species (piecewise constant over the interval);
  the state is carried across intervals; after each interval a linear readout produces the
  prediction for step ``n``.

Trainable parameters live in a dict pytree of **unconstrained** arrays; positive physical
quantities are obtained with :func:`birn.kinetics.positive` (D-0010). Encoder weights are
constrained nonnegative so that inputs cannot create negative concentrations; the readout
is unconstrained and linear so that it cannot hide the contribution of the reactor core.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from birn.kinetics import inverse_positive, positive
from birn.reactors import CompartmentNetwork, NetworkParameters, make_vector_field, simulate
from birn.readout import init_linear_readout, linear_readout
from birn.solvers import SolverConfig, solve

__all__ = [
    "TRAINING_SOLVER",
    "SequenceReactorModel",
    "StaticReactorModel",
    "count_parameters",
    "log_uniform",
]

# Adaptive integration for training (D-0020): learned encoder doses and rates make the
# dynamics stiffer during training, which made fixed-step RK4 diverge. Failed solves are
# not raised inside the training step; they turn the model output into NaN, which the
# training loop records as a failure.
TRAINING_SOLVER = SolverConfig(method="tsit5", rtol=1e-6, atol=1e-8, max_steps=4096, throw=False)


def log_uniform(key: jax.Array, shape: tuple[int, ...], low: float, high: float) -> jax.Array:
    """Samples whose logarithm is uniform on ``[log low, log high]``."""
    u = jax.random.uniform(key, shape)
    return jnp.exp(jnp.log(low) + u * (jnp.log(high) - jnp.log(low)))


def _input_indices(network: CompartmentNetwork, input_species) -> tuple[int, ...]:
    names = (input_species,) if isinstance(input_species, str) else tuple(input_species)
    if not names:
        raise ValueError("At least one input species is required.")
    return tuple(network.reactions.species_index(name) for name in names)  # raises if unknown


def _set_input_concentrations(network, indices, values) -> jax.Array:
    """Place ``values`` (length ``N * k``) into the ``k`` input species of every compartment."""
    k = len(indices)
    block = values.reshape(network.n_compartments, k)
    state = jnp.zeros(network.state_shape, dtype=values.dtype)
    return state.at[:, jnp.array(indices)].set(block)


def count_parameters(params) -> int:
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))


def _transport_params(network: CompartmentNetwork, key, conductance_range):
    k_passive, k_directed = jax.random.split(key)
    params = {}
    m = network.n_species
    if network.passive_edges.shape[0]:
        shape = (network.passive_edges.shape[0], m)
        params["raw_passive"] = inverse_positive(log_uniform(k_passive, shape, *conductance_range))
    if network.directed_edges.shape[0]:
        shape = (network.directed_edges.shape[0], m)
        params["raw_directed"] = inverse_positive(
            log_uniform(k_directed, shape, *conductance_range)
        )
    return params


def _physical_transport(params) -> dict:
    return {
        "passive_conductance": positive(params["raw_passive"]) if "raw_passive" in params else None,
        "directed_conductance": (
            positive(params["raw_directed"]) if "raw_directed" in params else None
        ),
    }


@dataclass(frozen=True, eq=False)
class StaticReactorModel:
    """Batch reactor network as a static nonlinear map ``x -> y``.

    ``x`` must be nonnegative with shape ``(n_inputs,)``. The initial concentration of each
    input species ``s`` in compartment ``i`` is ``b_is + sum_j x_j E_j,is`` with ``b, E >= 0``;
    all other species start at zero. Outputs are ``W vec(c(T)) + w0``. ``input_species`` may
    be one name or a tuple of names; ``input_scale`` multiplies the initial encoder range and
    bias (concentration scale of the inputs at initialization).
    """

    network: CompartmentNetwork
    n_inputs: int
    n_outputs: int = 1
    input_species: str | tuple[str, ...] = "A"
    horizon: float = 5.0
    solver: SolverConfig = field(default_factory=lambda: TRAINING_SOLVER)
    rate_range: tuple[float, float] = (0.1, 10.0)
    conductance_range: tuple[float, float] = (0.1, 1.0)
    encoder_range: tuple[float, float] = (0.2, 1.0)
    input_scale: float = 1.0
    readout_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.network.throughflow:
            raise ValueError("StaticReactorModel requires a closed network (throughflow=False).")
        _input_indices(self.network, self.input_species)  # raises if unknown
        if self.input_scale <= 0:
            raise ValueError("input_scale must be positive.")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive.")

    @property
    def n_features(self) -> int:
        return self.network.n_compartments * self.network.n_species

    def init(self, key: jax.Array) -> dict:
        net = self.network
        k_rates, k_transport, k_encoder, k_readout = jax.random.split(key, 4)
        rates = log_uniform(k_rates, (net.n_compartments, net.n_reactions), *self.rate_range)
        n_targets = net.n_compartments * len(_input_indices(net, self.input_species))
        encoder = jax.random.uniform(
            k_encoder,
            (self.n_inputs, n_targets),
            minval=self.input_scale * self.encoder_range[0],
            maxval=self.input_scale * self.encoder_range[1],
        )
        return {
            "raw_rates": inverse_positive(rates),
            **_transport_params(net, k_transport, self.conductance_range),
            "raw_encoder": inverse_positive(encoder),
            "raw_input_bias": inverse_positive(jnp.full(n_targets, 0.1 * self.input_scale)),
            "readout": init_linear_readout(
                k_readout, self.n_features, self.n_outputs, self.readout_scale
            ),
        }

    def network_parameters(self, params: dict) -> NetworkParameters:
        return NetworkParameters(
            rate_constants=positive(params["raw_rates"]), **_physical_transport(params)
        )

    def initial_concentrations(self, params: dict, x: jax.Array) -> jax.Array:
        dose = positive(params["raw_input_bias"]) + jnp.asarray(x) @ positive(params["raw_encoder"])
        indices = _input_indices(self.network, self.input_species)
        return _set_input_concentrations(self.network, indices, dose)

    def final_concentrations(self, params: dict, x: jax.Array) -> jax.Array:
        trajectory = simulate(
            self.network,
            self.network_parameters(params),
            self.initial_concentrations(params, x),
            jnp.array([0.0, self.horizon]),
            self.solver,
        )
        return jnp.where(trajectory.success, trajectory.concentrations[-1], jnp.nan)

    def apply(self, params: dict, x: jax.Array) -> jax.Array:
        """Outputs for one sample, shape ``(n_outputs,)``."""
        features = self.final_concentrations(params, x).reshape(-1)
        return linear_readout(params["readout"], features)

    def predict(self, params: dict, inputs: jax.Array) -> jax.Array:
        """Outputs for a batch ``(n_samples, n_inputs) -> (n_samples, n_outputs)``."""
        return jax.vmap(lambda x: self.apply(params, x))(inputs)


@dataclass(frozen=True, eq=False)
class SequenceReactorModel:
    """CSTR network driven by a piecewise-constant input sequence.

    For interval ``n`` (duration ``interval``) the feed concentration of ``input_species``
    into compartment ``i`` is ``b_i + sum_j u_n,j E_ji`` (``b, E >= 0``, other species are not
    fed); flows ``F_i > 0`` are trainable. The state at the end of interval ``n`` gives the
    prediction ``y_hat_n = W vec(c_n) + w0``, which may depend on ``u_0..u_n`` only (causal).
    """

    network: CompartmentNetwork
    n_inputs: int
    n_outputs: int = 1
    input_species: str | tuple[str, ...] = "A"
    interval: float = 1.0
    solver: SolverConfig = field(default_factory=lambda: TRAINING_SOLVER)
    rate_range: tuple[float, float] = (0.1, 10.0)
    conductance_range: tuple[float, float] = (0.1, 1.0)
    residence_time_range: tuple[float, float] = (1.0, 10.0)
    encoder_range: tuple[float, float] = (0.2, 1.0)
    input_scale: float = 1.0
    readout_scale: float = 0.1

    def __post_init__(self) -> None:
        if not self.network.throughflow:
            raise ValueError("SequenceReactorModel requires throughflow=True (CSTR network).")
        _input_indices(self.network, self.input_species)
        if self.input_scale <= 0:
            raise ValueError("input_scale must be positive.")
        if self.interval <= 0:
            raise ValueError("interval must be positive.")

    @property
    def n_features(self) -> int:
        return self.network.n_compartments * self.network.n_species

    def init(self, key: jax.Array) -> dict:
        net = self.network
        k_rates, k_transport, k_flow, k_encoder, k_readout = jax.random.split(key, 5)
        rates = log_uniform(k_rates, (net.n_compartments, net.n_reactions), *self.rate_range)
        residence = log_uniform(k_flow, (net.n_compartments,), *self.residence_time_range)
        flow = jnp.asarray(net.volumes) / residence
        n_targets = net.n_compartments * len(_input_indices(net, self.input_species))
        encoder = jax.random.uniform(
            k_encoder,
            (self.n_inputs, n_targets),
            minval=self.input_scale * self.encoder_range[0],
            maxval=self.input_scale * self.encoder_range[1],
        )
        return {
            "raw_rates": inverse_positive(rates),
            **_transport_params(net, k_transport, self.conductance_range),
            "raw_flow": inverse_positive(flow),
            "raw_encoder": inverse_positive(encoder),
            "raw_feed_bias": inverse_positive(jnp.full(n_targets, 0.1 * self.input_scale)),
            "readout": init_linear_readout(
                k_readout, self.n_features, self.n_outputs, self.readout_scale
            ),
        }

    def network_parameters(self, params: dict, u: jax.Array) -> NetworkParameters:
        feed_values = positive(params["raw_feed_bias"]) + jnp.asarray(u) @ positive(
            params["raw_encoder"]
        )
        indices = _input_indices(self.network, self.input_species)
        feed = _set_input_concentrations(self.network, indices, feed_values)
        return NetworkParameters(
            rate_constants=positive(params["raw_rates"]),
            flow_rate=positive(params["raw_flow"]),
            feed_concentration=feed,
            **_physical_transport(params),
        )

    def step(self, params: dict, amounts: jax.Array, u: jax.Array) -> jax.Array:
        """Advance the amounts over one input interval with the feed set by ``u``."""
        result = solve(
            make_vector_field(self.network),
            amounts,
            jnp.array([0.0, self.interval]),
            self.network_parameters(params, u),
            self.solver,
        )
        return jnp.where(result.success, result.ys[-1], jnp.nan)

    def apply(
        self, params: dict, inputs: jax.Array, initial_amounts: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Run a sequence ``(T, n_inputs)``; return outputs ``(T, n_outputs)`` and the
        concentrations ``(T, N, m)`` at the end of every interval."""
        inputs = jnp.asarray(inputs)
        if initial_amounts is None:
            initial_amounts = jnp.zeros(self.network.state_shape, dtype=inputs.dtype)
        volumes = jnp.asarray(self.network.volumes, dtype=inputs.dtype)[:, None]

        def body(amounts, u):
            amounts = self.step(params, amounts, u)
            concentrations = amounts / volumes
            output = linear_readout(params["readout"], concentrations.reshape(-1))
            return amounts, (output, concentrations)

        _, (outputs, concentrations) = jax.lax.scan(body, initial_amounts, inputs)
        return outputs, concentrations
