"""Differentiability: autodiff vs analytic sensitivities and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from birn import (
    CompartmentNetwork,
    NetworkParameters,
    SolverConfig,
    batch_reactor,
    inverse_positive,
    motifs,
    positive,
    simulate,
    topology,
)
from tolerances import FD_STEP, GRADIENT_ATOL, GRADIENT_RTOL, TIGHT


def test_first_order_sensitivity_matches_analytic():
    k, horizon = 0.9, 2.5
    network = batch_reactor(motifs.first_order_decay())
    ts = jnp.array([0.0, horizon])

    def final_a(raw_k):
        params = NetworkParameters(rate_constants=positive(raw_k))
        return simulate(network, params, [1.0, 0.0], ts, TIGHT).concentrations[-1, 0, 0]

    raw = inverse_positive(jnp.array([k]))
    grad = jax.grad(lambda r: final_a(r)[()])(raw)
    # dA/draw = dA/dk * dk/draw = (-T exp(-kT)) * sigmoid(raw)
    expected = -horizon * np.exp(-k * horizon) * jax.nn.sigmoid(raw)
    np.testing.assert_allclose(grad, expected, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL)


_NETWORK = CompartmentNetwork(
    motifs.memory_motif(), 2, volumes=[1.0, 1.7], passive_edges=topology.chain(2)
)
_C0 = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.2, 0.1, 0.0, 0.3]])
_TS = jnp.linspace(0.0, 3.0, 4)
_TARGET = jnp.full((3, 2, 4), 0.25)
_RAW = {
    "k": inverse_positive(
        jnp.array([[2.0, 1.0, 0.2, 0.1, 3.0, 0.5], [1.5, 0.7, 0.3, 0.05, 1.0, 0.8]])
    ),
    "g": inverse_positive(jnp.array([[0.4, 0.2, 0.1, 0.3]])),
}


def _loss(raw, solver):
    params = NetworkParameters(
        rate_constants=positive(raw["k"]), passive_conductance=positive(raw["g"])
    )
    c = simulate(_NETWORK, params, _C0, _TS, solver).concentrations[1:]
    return jnp.sum((c - _TARGET) ** 2)


def test_rk4_gradient_matches_central_finite_differences():
    solver = SolverConfig(method="rk4", rk4_substeps=50)
    flat, unravel = ravel_pytree(_RAW)
    loss_flat = jax.jit(lambda x: _loss(unravel(x), solver))
    autodiff = jax.grad(loss_flat)(flat)
    finite_diff = np.array(
        [
            (loss_flat(flat.at[i].add(FD_STEP)) - loss_flat(flat.at[i].add(-FD_STEP)))
            / (2 * FD_STEP)
            for i in range(flat.size)
        ]
    )
    assert np.all(np.isfinite(autodiff))
    np.testing.assert_allclose(autodiff, finite_diff, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL)


def test_adaptive_gradient_matches_fine_fixed_step_gradient():
    flat, unravel = ravel_pytree(_RAW)
    adaptive = jax.grad(lambda x: _loss(unravel(x), TIGHT))(flat)
    reference = jax.grad(lambda x: _loss(unravel(x), SolverConfig("rk4", rk4_substeps=400)))(flat)
    np.testing.assert_allclose(adaptive, reference, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL)


def test_rate_constant_recovery_by_gradient_descent():
    """End-to-end differentiability: recover k from noiseless analytic A -> B data."""
    k_true = 0.7
    ts = jnp.linspace(0.0, 5.0, 21)
    data_a = jnp.exp(-k_true * ts)
    data = jnp.stack([data_a, 1.0 - data_a], axis=-1)
    network = batch_reactor(motifs.first_order_decay())
    solver = SolverConfig(method="rk4", rk4_substeps=20)

    def loss(raw_k):
        params = NetworkParameters(rate_constants=positive(raw_k))
        c = simulate(network, params, [1.0, 0.0], ts, solver).concentrations[:, 0, :]
        return jnp.mean((c - data) ** 2)

    schedule = optax.exponential_decay(0.1, transition_steps=100, decay_rate=0.3)
    optimizer = optax.adam(schedule)
    raw = inverse_positive(jnp.array([0.2]))
    state = optimizer.init(raw)

    @jax.jit
    def step(raw, state):
        value, grad = jax.value_and_grad(loss)(raw)
        updates, state = optimizer.update(grad, state)
        return optax.apply_updates(raw, updates), state, value

    for _ in range(500):
        raw, state, _ = step(raw, state)
    k_fit = float(positive(raw)[0])
    assert abs(k_fit - k_true) / k_true < 1e-3, k_fit
