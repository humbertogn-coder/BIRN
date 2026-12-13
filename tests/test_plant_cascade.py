"""BIRN-Plant tanks in series: exact transition, references and residence-time density."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
import scipy.stats

from birn import solve
from birn.plant import (
    cascade_matrices,
    cascade_rollout,
    cascade_transition,
    cstr_step,
    erlang_rtd,
    erlang_step_response,
    tanks_in_series_rates,
)
from tolerances import PLANT_EXACT_ATOL, PLANT_EXACT_RTOL, PLANT_SOLVER_ATOL, TIGHT

HETEROGENEOUS = np.array([0.8, 2.5, 0.3, 1.2, 4.0])


def test_matrices_structure_and_holdup_balance():
    a, b = cascade_matrices(HETEROGENEOUS)
    expected = -np.diag(HETEROGENEOUS) + np.diag(HETEROGENEOUS[1:], k=-1)
    np.testing.assert_array_equal(a, expected)
    np.testing.assert_array_equal(b, [0.8, 0.0, 0.0, 0.0, 0.0])
    # Inventory per unit flow, sum_k x_k / a_k, changes at rate (inlet - outlet).
    holdup = 1.0 / HETEROGENEOUS
    np.testing.assert_allclose(holdup @ np.asarray(a), [0, 0, 0, 0, -1.0], atol=1e-15)
    np.testing.assert_allclose(holdup @ np.asarray(b), 1.0, atol=1e-15)


@pytest.mark.parametrize("dt", [0.05, 1.0, 7.5])
def test_transition_matches_scipy_and_is_row_stochastic(dt):
    a_d, b_d = cascade_transition(HETEROGENEOUS, dt)
    a, b = (np.asarray(m) for m in cascade_matrices(HETEROGENEOUS))
    augmented = np.zeros((6, 6))
    augmented[:5, :5], augmented[:5, 5] = a, b
    reference = scipy.linalg.expm(augmented * dt)
    np.testing.assert_allclose(a_d, reference[:5, :5], rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)
    np.testing.assert_allclose(b_d, reference[:5, 5], rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)
    assert np.all(np.asarray(a_d) >= -1e-14) and np.all(np.asarray(b_d) >= -1e-14)
    np.testing.assert_allclose(np.asarray(a_d).sum(axis=1) + np.asarray(b_d), 1.0, atol=1e-12)


def test_single_tank_cascade_equals_cstr_step():
    a_d, b_d = cascade_transition(np.array([0.7]), 1.3)
    np.testing.assert_allclose(
        a_d[0, 0] * 0.4 + b_d[0] * 0.9,
        cstr_step(0.4, 0.9, 1.3, 0.7),
        rtol=PLANT_EXACT_RTOL,
        atol=PLANT_EXACT_ATOL,
    )


def test_transition_semigroup_property():
    a1, b1 = (np.asarray(m) for m in cascade_transition(HETEROGENEOUS, 0.6))
    a2, b2 = cascade_transition(HETEROGENEOUS, 1.2)
    np.testing.assert_allclose(a1 @ a1, a2, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)
    np.testing.assert_allclose(a1 @ b1 + b1, b2, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)


@pytest.mark.parametrize(("n_tanks", "total_time"), [(1, 2.0), (4, 3.0), (16, 5.0), (64, 3.0)])
def test_step_response_matches_incomplete_gamma(n_tanks, total_time):
    rates = tanks_in_series_rates(n_tanks, total_time)
    states = cascade_rollout(np.ones(24), rates, dt=0.5)
    t = 0.5 * np.arange(1, 25)[:, None]
    stages = np.arange(1, n_tanks + 1)[None, :]
    expected = scipy.stats.gamma.cdf(t * (n_tanks / total_time), a=stages)
    np.testing.assert_allclose(states, expected, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL)
    np.testing.assert_allclose(
        erlang_step_response(t, stages, n_tanks / total_time),
        expected,
        rtol=PLANT_EXACT_RTOL,
        atol=PLANT_EXACT_ATOL,
    )


def test_impulse_response_of_last_stage_is_the_rtd():
    n_tanks, total_time = 8, 4.0
    rates = tanks_in_series_rates(n_tanks, total_time)
    # A unit impulse into the first tank sets c_1(0+) = a; afterwards the feed is zero.
    impulse_state = jnp.zeros(n_tanks).at[0].set(rates[0])
    states = cascade_rollout(np.zeros(60), rates, dt=0.25, state0=impulse_state)
    t = 0.25 * np.arange(1, 61)
    np.testing.assert_allclose(
        states[:, -1],
        erlang_rtd(t, n_tanks, rates[0]),
        rtol=PLANT_EXACT_RTOL,
        atol=PLANT_EXACT_ATOL,
    )


def test_rollout_matches_tight_adaptive_solve():
    rng = np.random.default_rng(3)
    inputs = rng.uniform(0.0, 1.0, 12)
    a, b = cascade_matrices(HETEROGENEOUS)
    exact = cascade_rollout(inputs, HETEROGENEOUS, dt=0.7)
    state = jnp.zeros(5)
    for j, u in enumerate(inputs):
        result = solve(lambda t, x, args: a @ x + b * args, state, [0.0, 0.7], u, TIGHT)
        state = result.ys[-1]
        np.testing.assert_allclose(exact[j], state, rtol=0.0, atol=PLANT_SOLVER_ATOL)


def test_sequential_single_tank_updates_are_only_an_approximation():
    """Updating tanks one after another with the upstream state frozen is not the cascade."""
    rates, inputs = np.array([1.0, 1.0, 1.0]), np.array([1.0, 0.0, 0.5, 1.0])

    def split_rollout(substeps):
        state, out = np.zeros(3), []
        for u in inputs:
            for _ in range(substeps):
                upstream = np.concatenate([[u], state[:-1]])
                state = np.asarray(cstr_step(state, upstream, 1.0 / substeps, rates))
            out.append(state)
        return np.array(out)

    exact = np.asarray(cascade_rollout(inputs, rates))
    errors = [np.abs(split_rollout(m) - exact).max() for m in (1, 2, 4, 8, 16)]
    assert errors[0] > 1e-2  # not a round-off difference
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    # First-order convergence: the ratio tends to 2 as the substep shrinks
    # (measured 2.41, 2.19, 2.09, 2.04).
    assert np.all(np.diff(errors) < 0.0)
    assert np.all(np.abs(ratios[-2:] - 2.0) < 0.15)


def test_zero_rate_stage_holds_its_state():
    states = cascade_rollout(np.ones(5), np.array([1.0, 0.0]), state0=np.array([0.0, 0.3]))
    np.testing.assert_allclose(states[:, 1], 0.3, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(("n_tanks", "total_time"), [(1, 1.5), (4, 3.0), (32, 12.0)])
def test_rtd_normalization_mean_variance(n_tanks, total_time):
    rate = n_tanks / total_time
    t = np.linspace(0.0, 30.0 * total_time, 600_001)
    density = np.asarray(erlang_rtd(t, n_tanks, rate))
    assert np.all(density >= 0.0)
    np.testing.assert_allclose(
        density, scipy.stats.gamma.pdf(t, a=n_tanks, scale=1 / rate), rtol=1e-9, atol=1e-12
    )
    mass = np.trapezoid(density, t)
    mean = np.trapezoid(t * density, t)
    variance = np.trapezoid((t - mean) ** 2 * density, t)
    np.testing.assert_allclose(mass, 1.0, rtol=1e-6)
    np.testing.assert_allclose(mean, total_time, rtol=1e-6)
    np.testing.assert_allclose(variance, total_time**2 / n_tanks, rtol=1e-5)
    assert float(erlang_rtd(-1.0, n_tanks, rate)) == 0.0


def test_rtd_is_the_derivative_of_the_outlet_step_response():
    n_tanks, rate = 6, 1.7
    t = jnp.linspace(0.1, 8.0, 40)
    slope = jax.vmap(jax.grad(lambda s: erlang_step_response(s, n_tanks, rate)))(t)
    np.testing.assert_allclose(slope, erlang_rtd(t, n_tanks, rate), rtol=1e-7, atol=1e-10)


def test_invalid_arguments():
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError):
            tanks_in_series_rates(bad, 1.0)
    with pytest.raises(ValueError):
        tanks_in_series_rates(3, 0.0)
    with pytest.raises(ValueError):
        cascade_matrices(np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        cascade_transition(np.array([1.0]), 0.0)
    with pytest.raises(ValueError):
        cascade_rollout(np.ones((3, 1)), np.array([1.0]))
