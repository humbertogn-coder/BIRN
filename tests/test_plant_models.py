"""BIRN-Plant Phases 2-3 building blocks: tasks, gamma memory, reaction unit, feature models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats

from birn.baselines import esn_features, lag_product_features, lagged_inputs, make_linear_ssm
from birn.kinetics import positive
from birn.network import TRAINING_SOLVER
from birn.plant import (
    cstr_bank,
    delay_line,
    gamma_memory_rollout,
    make_cascade,
    make_delay_bank,
    make_gamma_memory,
    make_hybrid,
    make_linear_plant,
    make_tank_bank,
    make_tapped_delay,
    reaction_cstr_rollout,
    weak_reaction_rollout,
)
from birn.tasks import delay_task, delayed_product, multi_delay_task
from tolerances import PLANT_EXACT_ATOL, PLANT_EXACT_RTOL, PLANT_SOLVER_ATOL, TIGHT

KEY = jax.random.PRNGKey(0)
INPUTS = jnp.asarray(np.random.default_rng(21).uniform(0.0, 1.0, (60, 1)))


# ------------------------------------------------------------------------------------ tasks
def test_multi_delay_task_matches_single_delay_tasks():
    u, y, warmup = multi_delay_task(200, (1, 3, 10), seed=5)
    assert y.shape == (200, 3) and warmup == 10
    for column, delay in enumerate((1, 3, 10)):
        u_single, y_single, _ = delay_task(200, delay, seed=5)
        np.testing.assert_array_equal(u, u_single)
        np.testing.assert_array_equal(y[:, [column]], y_single)
    with pytest.raises(ValueError):
        multi_delay_task(10, (), seed=0)
    with pytest.raises(ValueError):
        multi_delay_task(10, (1.5,), seed=0)


def test_delayed_product_definition_and_causality():
    u, y, warmup = delayed_product(300, 5, seed=7)
    assert warmup == 5 and u.shape == y.shape == (300, 1)
    np.testing.assert_array_equal(y[5:, 0], u[5:, 0] * u[:-5, 0])
    np.testing.assert_array_equal(y[:5], 0.0)
    assert u.min() >= 0.0 and u.max() <= 1.0
    with pytest.raises(ValueError):
        delayed_product(10, 0, seed=0)


# ----------------------------------------------------------------------------- gamma memory
def test_gamma_memory_with_mu_one_is_the_tapped_delay_line():
    u = INPUTS[:, 0]
    taps, _ = delay_line(u, jnp.arange(6.0), 5)
    np.testing.assert_array_equal(gamma_memory_rollout(u, 1.0, 6), taps)


@pytest.mark.parametrize("mu", [0.3, 0.7])
def test_gamma_memory_impulse_response_is_negative_binomial(mu):
    impulse = np.zeros(80)
    impulse[0] = 1.0
    taps = np.asarray(gamma_memory_rollout(impulse, mu, 5))
    j = np.arange(80)
    np.testing.assert_array_equal(taps[:, 0], impulse)
    for k in range(1, 5):
        # tap k answers at lag j with P(the k-th success occurs at trial j), j >= k
        expected = scipy.stats.nbinom.pmf(j - k, k, mu)
        np.testing.assert_allclose(
            taps[:, k], expected, rtol=PLANT_EXACT_RTOL, atol=PLANT_EXACT_ATOL
        )
        np.testing.assert_allclose((j * taps[:, k]).sum(), k / mu, rtol=1e-6)  # mean delay


def test_gamma_memory_validation():
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            gamma_memory_rollout(np.ones(4), bad, 3)
    with pytest.raises(ValueError):
        gamma_memory_rollout(np.ones(4), 0.5, 0)


def test_tank_bank_with_one_input_per_tank():
    rng = np.random.default_rng(3)
    inputs, rates = rng.uniform(0, 1, (25, 3)), np.array([0.2, 1.0, 3.0])
    together = cstr_bank(inputs, rates)
    for k in range(3):
        np.testing.assert_allclose(
            together[:, k], cstr_bank(inputs[:, k], rates[k : k + 1])[:, 0], rtol=0, atol=1e-15
        )
    with pytest.raises(ValueError):
        cstr_bank(inputs[:, :2], rates)


# ---------------------------------------------------------------------------- reaction unit
def reaction_fixture(solver):
    rng = np.random.default_rng(4)
    a_in, b_in = rng.uniform(0, 1, (30, 3)), rng.uniform(0, 1, (30, 3))
    kf, kr, rate = (
        jnp.array([0.5, 2.0, 8.0]),
        jnp.array([0.0, 0.3, 1.0]),
        jnp.array([1.0, 0.4, 2.5]),
    )
    return a_in, b_in, rate, reaction_cstr_rollout(a_in, b_in, kf, kr, rate, solver)


def test_reaction_unit_moieties_follow_the_inert_tank_exactly():
    a_in, b_in, rate, states = reaction_fixture(TIGHT)
    assert states.shape == (30, 3, 3)
    np.testing.assert_allclose(
        states[:, :, 0] + states[:, :, 2], cstr_bank(a_in, rate), rtol=0, atol=PLANT_SOLVER_ATOL
    )
    np.testing.assert_allclose(
        states[:, :, 1] + states[:, :, 2], cstr_bank(b_in, rate), rtol=0, atol=PLANT_SOLVER_ATOL
    )
    assert float(states.min()) >= 0.0


def test_reaction_unit_training_solver_close_to_tight_solver():
    _, _, _, tight = reaction_fixture(TIGHT)
    _, _, _, training = reaction_fixture(TRAINING_SOLVER)
    np.testing.assert_allclose(training, tight, rtol=0, atol=1e-5)


def test_reaction_unit_steady_state_and_weak_reaction_limit():
    a_in, b_in, kr, rate = 0.8, 0.6, 0.2, 1.5
    feeds = np.full((200, 1), 1.0)
    for kf in (1e-3, 2.0):
        final = reaction_cstr_rollout(a_in * feeds, b_in * feeds, kf, kr, rate, TIGHT)[-1, 0]
        a, b, p = (float(v) for v in final)
        # Steady state: dilution of P balances the net reaction rate; moieties equal the feeds.
        np.testing.assert_allclose(kf * a * b - kr * p, rate * p, rtol=0, atol=1e-9)
        np.testing.assert_allclose([a + p, b + p], [a_in, b_in], rtol=0, atol=1e-9)
    # Weak reaction: P -> kf a_in b_in / (rate + kr), relative error of order kf.
    feeds = np.ones((200, 1))
    p = float(reaction_cstr_rollout(a_in * feeds, b_in * feeds, 1e-3, kr, rate, TIGHT)[-1, 0, 2])
    np.testing.assert_allclose(p, 1e-3 * a_in * b_in / (rate + kr), rtol=5e-3)


def test_weak_reaction_closed_form_is_the_small_kf_limit():
    a_in, b_in, rate, _ = reaction_fixture(TIGHT)
    weak = np.asarray(weak_reaction_rollout(a_in, b_in, rate))
    assert weak.shape == (30, 3) and np.all(weak >= 0.0)
    errors = []
    for kf in (1e-3, 1e-4, 1e-5):
        kinetic = np.asarray(reaction_cstr_rollout(a_in, b_in, kf, 0.0, rate, TIGHT))[:, :, 2]
        errors.append(np.abs(kinetic / kf - weak).max())
        assert errors[-1] < 5.0 * kf  # first order in kf (measured: about 2.8 kf)
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    np.testing.assert_allclose(ratios, 10.0, rtol=0.05)


def test_reaction_unit_without_reaction_is_an_inert_tank():
    a_in, b_in, rate, _ = reaction_fixture(TIGHT)
    states = reaction_cstr_rollout(a_in, b_in, 0.0, 0.0, rate, TIGHT)
    np.testing.assert_allclose(
        states[:, :, 0], cstr_bank(a_in, rate), rtol=0, atol=PLANT_SOLVER_ATOL
    )
    np.testing.assert_array_equal(states[:, :, 2], 0.0)


# ----------------------------------------------------------------------------- feature models
def all_models():
    return {
        "tapped": make_tapped_delay(8),
        "delay_fixed": make_delay_bank(4, 30, trainable=False),
        "delay_learned": make_delay_bank(4, 30, trainable=True),
        "bank_fixed": make_tank_bank(KEY, 5, trainable=False),
        "bank_random": make_tank_bank(KEY, 5, trainable=False, init="random"),
        "bank_learned": make_tank_bank(KEY, 5, trainable=True),
        "cascade_fixed": make_cascade(6, "fixed"),
        "cascade_total": make_cascade(6, "total"),
        "cascade_stage": make_cascade(6, "stage"),
        "gamma_fixed": make_gamma_memory(6, trainable=False),
        "gamma_learned": make_gamma_memory(6, trainable=True),
        "linear_plant": make_linear_plant(KEY, 3, 3, 4, 30),
        "hybrid_product": make_hybrid(KEY, 3, 3, 2, 30, "product"),
        "hybrid_weak": make_hybrid(KEY, 3, 3, 2, 30, "weak"),
        "hybrid_kinetic": make_hybrid(KEY, 3, 3, 2, 30, "kinetic", TRAINING_SOLVER),
    }


@pytest.mark.parametrize("name", sorted(all_models()))
def test_feature_models_shape_causality_and_gradients(name):
    params, features, info, describe = all_models()[name]
    out = np.asarray(features(params, INPUTS))
    assert out.shape == (60, info.n_features) and np.all(np.isfinite(out))
    # Causality: later inputs do not change earlier features.
    changed = INPUTS.at[41:].set(0.123)
    np.testing.assert_array_equal(np.asarray(features(params, changed))[:41], out[:41])
    trainable = name.split("_")[-1] in (
        "learned",
        "total",
        "stage",
        "plant",
        "product",
        "weak",
        "kinetic",
    )
    assert (len(params) > 0) == trainable
    if trainable:
        grads = jax.grad(lambda p: jnp.sum(features(p, INPUTS) ** 2))(params)
        leaves = jax.tree_util.tree_leaves(grads)
        assert all(np.all(np.isfinite(leaf)) for leaf in leaves)
        assert any(np.any(np.asarray(leaf) != 0.0) for leaf in leaves)
    assert isinstance(describe(params), dict)


def test_fixed_and_trainable_models_coincide_at_initialisation():
    for fixed, learned in (
        ("delay_fixed", "delay_learned"),
        ("bank_fixed", "bank_learned"),
        ("cascade_fixed", "cascade_total"),
        ("cascade_fixed", "cascade_stage"),
        ("gamma_fixed", "gamma_learned"),
    ):
        models = all_models()
        np.testing.assert_allclose(
            models[fixed][1](models[fixed][0], INPUTS),
            models[learned][1](models[learned][0], INPUTS),
            rtol=1e-9,
            atol=1e-12,
        )


def test_accounting_counts():
    models = all_models()
    assert models["tapped"][2] == (8, 0, 8)
    assert models["delay_learned"][2] == (4, 0, 32)
    assert models["bank_learned"][2] == (5, 5, 0)
    assert models["cascade_total"][2] == (6, 6, 0)
    assert models["gamma_learned"][2] == (6, 5, 0)
    assert models["linear_plant"][2] == (10, 7, 32)
    assert models["hybrid_product"][2] == (8, 5, 32)
    assert models["hybrid_weak"][2] == (8, 9, 32)
    assert models["hybrid_kinetic"][2] == (8, 9, 32)


def test_product_units_equal_filtered_product_of_their_taps():
    params, features, _, describe = make_hybrid(KEY, 3, 3, 2, 30, "product")
    values = describe(params)["units"]
    taps, _ = delay_line(INPUTS[:, 0], jnp.array(values["delay_a"] + values["delay_b"]), 30)
    expected = cstr_bank(taps[:, :2] * taps[:, 2:], 1.0 / jnp.array(values["tau"]))
    np.testing.assert_allclose(features(params, INPUTS)[:, 6:], expected, rtol=1e-12, atol=1e-14)


def test_kinetic_units_approach_weak_units_for_small_rate_constants():
    params, features, _, _ = make_hybrid(KEY, 3, 3, 2, 30, "kinetic", TIGHT)
    unit = {
        **params["unit"],
        "raw_kf": params["unit"]["raw_kf"] - 12.0,
        "raw_kr": params["unit"]["raw_kr"] - 40.0,
    }
    kinetic = np.asarray(features({**params, "unit": unit}, INPUTS))[:, 6:]
    w_params, w_features, _, _ = make_hybrid(KEY, 3, 3, 2, 30, "weak")
    shared = {**w_params, "unit": {k: unit[k] for k in w_params["unit"]}}
    weak = np.asarray(w_features(shared, INPUTS))[:, 6:]
    kf = np.asarray(positive(unit["raw_kf"]))
    assert np.all(kf < 1e-4)
    np.testing.assert_allclose(kinetic, kf * weak, rtol=5e-4, atol=1e-12)


# ---------------------------------------------------------------------------------- controls
def test_lag_product_features():
    u = np.asarray(INPUTS)
    features = lag_product_features(u, 4)
    assert features.shape == (60, 4 + 10)
    lags = lagged_inputs(u, 4)
    np.testing.assert_array_equal(features[:, :4], lags)
    np.testing.assert_array_equal(features[:, 4], lags[:, 0] ** 2)
    np.testing.assert_array_equal(features[:, 7], lags[:, 0] * lags[:, 3])


def test_linear_state_space_controls():
    params, features = make_linear_ssm(KEY, 4, "diagonal")
    states = np.asarray(features(params, INPUTS))
    pole, gain, x = np.asarray(jax.nn.sigmoid(params["raw_pole"])), np.asarray(params["gain"]), 0
    for j in range(60):
        x = pole * x + gain * float(INPUTS[j, 0])
        np.testing.assert_allclose(states[j], x, rtol=1e-12, atol=1e-14)
    d_params, d_features = make_linear_ssm(KEY, 4, "dense")
    assert np.asarray(d_features(d_params, INPUTS)).shape == (60, 4)
    radius = np.max(np.abs(np.linalg.eigvals(np.asarray(d_params["matrix"]))))
    np.testing.assert_allclose(radius, 0.9, rtol=1e-9)
    with pytest.raises(ValueError):
        make_linear_ssm(KEY, 4, "other")


def test_esn_features_are_deterministic_per_seed():
    a, b, c = (esn_features(s, np.asarray(INPUTS), n_units=8) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (60, 8) and not np.array_equal(a, c) and np.all(np.abs(a) < 1.0)
