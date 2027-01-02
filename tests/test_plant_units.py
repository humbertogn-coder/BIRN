"""BIRN-Plant units: exact mixed-tank update, batch activation and algebraic routing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import solve
from birn.plant import (
    bounded_time_constant,
    cstr_bank,
    cstr_step,
    mix_signals,
    mix_streams,
    second_order_batch,
    separate_species,
    split_stream,
)
from tolerances import (
    PLANT_EXACT_ATOL,
    PLANT_EXACT_RTOL,
    PLANT_ROUTING_ATOL,
    PLANT_SOLVER_ATOL,
    TIGHT,
)


# ------------------------------------------------------------------------------- mixed tank
def test_cstr_step_matches_closed_form():
    m0, u, dt, tau = 0.3, 1.7, 0.8, 2.5
    expected = m0 * np.exp(-dt / tau) + (1.0 - np.exp(-dt / tau)) * u
    np.testing.assert_allclose(
        cstr_step(m0, u, dt, 1.0 / tau), expected, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL
    )


def test_cstr_step_matches_tight_adaptive_solve():
    m0, u, dt, rate = 0.3, 1.7, 0.8, 0.4
    reference = solve(lambda t, m, args: rate * (u - m), jnp.array(m0), [0.0, dt], None, TIGHT)
    np.testing.assert_allclose(
        cstr_step(m0, u, dt, rate), reference.ys[-1], rtol=0.0, atol=PLANT_SOLVER_ATOL
    )


def test_cstr_step_limits():
    # Zero flow (closed valve) leaves the state unchanged, exactly.
    assert float(cstr_step(0.37, 5.0, 3.0, 0.0)) == 0.37
    # A very fast tank reaches the inlet value.
    np.testing.assert_allclose(cstr_step(0.37, 5.0, 1.0, 1e3), 5.0, rtol=0.0, atol=PLANT_EXACT_ATOL)
    # Tiny rate * dt: the gain is computed without cancellation (relative accuracy).
    np.testing.assert_allclose(cstr_step(0.0, 1.0, 1e-6, 1e-6), 1e-12, rtol=1e-9, atol=0.0)


def test_cstr_step_composes_over_split_steps():
    m0, u, rate = 0.2, 0.9, 0.7
    full = cstr_step(m0, u, 1.0, rate)
    split = cstr_step(cstr_step(cstr_step(m0, u, 0.25, rate), u, 0.35, rate), u, 0.4, rate)
    np.testing.assert_allclose(split, full, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)


def test_cstr_step_is_a_convex_combination():
    rng = np.random.default_rng(0)
    m, u = rng.uniform(0, 2, 200), rng.uniform(0, 2, 200)
    out = np.asarray(cstr_step(m, u, rng.uniform(0.01, 5, 200), rng.uniform(0, 10, 200)))
    assert np.all(out >= np.minimum(m, u) - 1e-15) and np.all(out <= np.maximum(m, u) + 1e-15)


def test_cstr_step_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        cstr_step(0.0, 1.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        cstr_step(0.0, 1.0, 1.0, -0.1)
    with pytest.raises(ValueError):
        cstr_step(0.0, 1.0, 1.0, np.inf)


def test_cstr_bank_matches_recursion_and_step_response():
    rng = np.random.default_rng(1)
    u = rng.uniform(0.0, 1.0, 50)
    rates = np.array([0.05, 0.3, 1.0, 4.0])
    states = cstr_bank(u, rates)
    assert states.shape == (50, 4)
    expected, m = np.zeros((50, 4)), np.zeros(4)
    for j in range(50):
        m = m * np.exp(-rates) + (1.0 - np.exp(-rates)) * u[j]
        expected[j] = m
    np.testing.assert_allclose(states, expected, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)
    # Unit step from rest: 1 - exp(-t / tau) at the end of every interval.
    step = cstr_bank(np.ones(20), rates, dt=0.5)
    t = 0.5 * np.arange(1, 21)[:, None]
    np.testing.assert_allclose(
        step, 1.0 - np.exp(-t * rates), rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL
    )


def test_cstr_bank_irregular_sampling_matches_regular_substeps():
    # A constant input over irregular intervals gives the same states as the closed form.
    dts = np.array([0.1, 0.7, 0.2, 1.5, 0.05])
    rates = np.array([0.5, 2.0])
    states = cstr_bank(np.full(5, 0.8), rates, dt=dts, state0=np.array([0.1, 0.0]))
    t = np.cumsum(dts)[:, None]
    expected = 0.8 + (np.array([0.1, 0.0]) - 0.8) * np.exp(-t * rates)
    np.testing.assert_allclose(states, expected, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)


def test_cstr_bank_jit_and_validation():
    u, rates = jnp.linspace(0.0, 1.0, 7), jnp.array([0.2, 1.0, 3.0])
    np.testing.assert_array_equal(jax.jit(cstr_bank)(u, rates), cstr_bank(u, rates))
    with pytest.raises(ValueError):
        cstr_bank(u, rates, dt=0.0)
    with pytest.raises(ValueError):
        cstr_bank(u[:, None], rates)


def test_bounded_time_constant():
    tau = np.asarray(bounded_time_constant(np.array([-50.0, 0.0, 50.0]), 0.5, 20.0))
    np.testing.assert_allclose(tau, [0.5, 10.25, 20.0], rtol=1e-12)
    for bad in ((0.0, 1.0), (2.0, 1.0), (1.0, np.inf)):
        with pytest.raises(ValueError):
            bounded_time_constant(0.0, *bad)


# -------------------------------------------------------------------------- batch activation
def test_second_order_batch_matches_closed_form_and_solver():
    a0, k, t = 1.3, 0.9, 2.0
    out = second_order_batch(a0, k * t)
    np.testing.assert_allclose(
        out, a0 / (1.0 + k * t * a0), rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL
    )
    reference = solve(lambda s, a, args: -k * a**2, jnp.array(a0), [0.0, t], None, TIGHT)
    np.testing.assert_allclose(out, reference.ys[-1], rtol=0.0, atol=PLANT_SOLVER_ATOL)


def test_second_order_batch_properties():
    x = np.linspace(0.0, 50.0, 101)
    out = np.asarray(second_order_batch(x, 0.5))
    assert out[0] == 0.0 and np.all(np.diff(out) > 0.0) and np.all(out < 1.0 / 0.5)
    np.testing.assert_array_equal(second_order_batch(x, 0.0), x)  # no reaction
    with pytest.raises(ValueError):
        second_order_batch(-0.1, 1.0)
    with pytest.raises(ValueError):
        second_order_batch(0.1, -1.0)


# ----------------------------------------------------------------------------------- routing
def test_mix_signals_is_softmax_convex_combination():
    signals = np.array([[1.0, 4.0], [3.0, 0.0], [5.0, 2.0]])
    logits = np.array([0.2, -1.0, 0.7])
    weights = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(mix_signals(logits, signals), weights @ signals, rtol=1e-12)
    np.testing.assert_allclose(mix_signals(np.zeros(3), signals), signals.mean(axis=0), rtol=1e-12)
    with pytest.raises(ValueError):
        mix_signals(np.zeros(2), signals)


def test_mix_streams_conserves_species_flux():
    rng = np.random.default_rng(2)
    flows, conc = rng.uniform(0.0, 3.0, 4), rng.uniform(0.0, 2.0, (4, 3))
    total, outlet = mix_streams(flows, conc)
    np.testing.assert_allclose(total, flows.sum(), rtol=1e-14)
    np.testing.assert_allclose(total * outlet, flows @ conc, rtol=0.0, atol=PLANT_ROUTING_ATOL)
    # A stream with zero flow does not change the outlet.
    flows[1] = 0.0
    _, without = mix_streams(np.delete(flows, 1), np.delete(conc, 1, axis=0))
    np.testing.assert_allclose(mix_streams(flows, conc)[1], without, rtol=0.0, atol=1e-14)


def test_mix_streams_zero_flow_convention_and_validation():
    total, outlet = mix_streams(np.zeros(2), np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert float(total) == 0.0 and np.all(np.asarray(outlet) == 0.0)
    grad = jax.grad(lambda q: mix_streams(q, jnp.ones((2, 2)))[1].sum())(jnp.zeros(2))
    assert np.all(np.isfinite(grad))
    with pytest.raises(ValueError):
        mix_streams(np.array([1.0, -0.1]), np.ones((2, 2)))
    with pytest.raises(ValueError):
        mix_streams(np.ones(3), np.ones((2, 2)))


def test_split_stream_conserves_flow_and_composition():
    flow, conc, beta = 2.5, np.array([0.4, 1.1, 0.0]), np.array([0.2, 0.5, 0.3])
    flows, concs = split_stream(flow, conc, beta)
    np.testing.assert_allclose(flows.sum(), flow, rtol=0.0, atol=PLANT_ROUTING_ATOL)
    np.testing.assert_allclose(
        (flows[:, None] * concs).sum(axis=0), flow * conc, rtol=0.0, atol=PLANT_ROUTING_ATOL
    )
    np.testing.assert_array_equal(concs, np.tile(conc, (3, 1)))
    for bad in (np.array([0.5, 0.6]), np.array([1.2, -0.2])):
        with pytest.raises(ValueError):
            split_stream(flow, conc, bad)
    with pytest.raises(ValueError):
        split_stream(-1.0, conc, beta)


def test_separate_species_accounts_for_every_species_once():
    flux = np.array([1.0, 0.3, 2.2])
    alpha = np.array([[1.0, 0.0], [0.25, 0.75], [0.6, 0.4]])
    outlets = separate_species(flux, alpha)
    assert outlets.shape == (2, 3)
    np.testing.assert_allclose(outlets.sum(axis=0), flux, rtol=0.0, atol=PLANT_ROUTING_ATOL)
    np.testing.assert_allclose(outlets[0], [1.0, 0.075, 1.32], rtol=1e-12)
    with pytest.raises(ValueError):
        separate_species(flux, np.array([[0.5, 0.4], [0.5, 0.5], [1.0, 0.0]]))


def test_split_then_mix_returns_the_original_stream():
    flow, conc = 1.7, np.array([0.9, 0.1])
    flows, concs = split_stream(flow, conc, np.array([0.1, 0.6, 0.3]))
    total, outlet = mix_streams(flows, concs)
    np.testing.assert_allclose(total, flow, rtol=0.0, atol=PLANT_ROUTING_ATOL)
    np.testing.assert_allclose(outlet, conc, rtol=0.0, atol=PLANT_ROUTING_ATOL)
