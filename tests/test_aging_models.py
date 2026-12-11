"""Ageing-study models: exact representation of the generator, invariants, causality."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn.aging.generator import S0, TRUE_PARAMETERS, make_cell_set
from birn.aging.models import (
    EA_UNIT,
    BIRNPhysicsModel,
    MechanisticModel,
    NeuralODEModel,
    PINNModel,
    RecurrentModel,
    SemiEmpiricalModel,
    make_model,
    training_stats,
)

SPEC = {
    "n_cells": 6,
    "temperature_c": [[0, 50]],
    "charge_rate": [0.3, 2.0],
    "discharge_rate": [0.5, 1.0],
    "log_multiplier_sd": 0.3,
}
CELLS = make_cell_set(SPEC, 600, seed=3)
COND = jnp.asarray(
    np.stack(
        [
            CELLS.conditions.temperature,
            CELLS.conditions.charge_rate,
            CELLS.conditions.discharge_rate,
        ],
        axis=1,
    )
)
Z_TRUE = jnp.asarray(np.log(CELLS.conditions.multipliers))
STATS = training_stats(np.asarray(COND), CELLS.capacity, CELLS.inefficiency)


def simulate(model, theta, z=Z_TRUE, n=600):
    return jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(theta, z, COND, n)


@pytest.mark.parametrize("model", [MechanisticModel(), BIRNPhysicsModel()])
def test_true_parameters_reproduce_the_generator(model):
    pred = simulate(model, model.true_parameters(TRUE_PARAMETERS))
    np.testing.assert_allclose(pred["Q"], CELLS.capacity, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pred["eps"], CELLS.inefficiency, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pred["sei"], CELLS.sei, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pred["dead"], CELLS.dead, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pred["ox"], CELLS.oxidation, rtol=0, atol=1e-15)


@pytest.mark.parametrize("name", ["mechanistic", "birn_physics", "semi_empirical"])
def test_lithium_balance_holds_for_any_parameters(name):
    model = make_model(name)
    theta = model.init(jax.random.PRNGKey(1), STATS, perturb=True)
    pred = simulate(model, theta, z=0.5 * Z_TRUE)
    np.testing.assert_allclose(pred["Q"] + pred["sei"] + pred["dead"], 1 + S0, rtol=0, atol=1e-12)


def test_capacity_never_negative_with_absurd_rates():
    model = MechanisticModel()
    theta = {**model.true_parameters(TRUE_PARAMETERS), "log_kp": jnp.asarray(8.0)}
    pred = simulate(model, theta)
    assert np.all(np.asarray(pred["Q"]) >= 0.0) and np.all(np.isfinite(pred["eps"]))


def test_birn_orders_are_bounded_and_sei_is_passivating():
    model = BIRNPhysicsModel()
    theta = model.init(jax.random.PRNGKey(0), STATS)
    theta = {**theta, "orders": theta["orders"] + 100.0, "rho_sei": jnp.asarray(50.0)}
    d = model.describe(theta)
    orders = np.array(d["orders"])
    assert np.all(np.abs(orders) <= 3.0) and -3.0 <= orders[0, 0] < 0.0
    assert np.all(np.isfinite(simulate(model, theta)["Q"]))


def test_init_does_not_use_true_values():
    for name in ("mechanistic", "birn_physics", "semi_empirical"):
        d = make_model(name).describe(make_model(name).init(jax.random.PRNGKey(0), STATS))
        for key in ("Ea_s", "Ea_p", "Ea_o"):
            assert d[key] == pytest.approx(EA_UNIT)  # generic 50 kJ/mol for every mechanism


def test_semi_empirical_decomposition():
    model = SemiEmpiricalModel()
    theta = model.init(jax.random.PRNGKey(0), STATS)
    pred = simulate(model, theta)
    assert pred["Q"].shape == (6, 600)
    assert np.all(np.diff(np.asarray(pred["dead"]), axis=1) >= 0)
    np.testing.assert_allclose(np.asarray(pred["ox"])[:, 0], np.asarray(pred["ox"])[:, -1])


def test_pinn_initial_conditions_conservation_and_residual_derivative():
    model = PINNModel()
    theta = model.init(jax.random.PRNGKey(0), STATS)
    states = model._states(theta["net"], jnp.asarray(0.0), COND[0], Z_TRUE[0])
    np.testing.assert_allclose(states, [S0, 0.0, 1.0], atol=1e-15)
    pred = model.simulate(theta, Z_TRUE[0], COND[0], 600)
    np.testing.assert_allclose(pred["Q"] + pred["sei"] + pred["dead"], 1 + S0, atol=1e-12)
    # The residual uses d(states)/d(tau); compare with a central difference.
    tau, h = 0.37, 1e-6
    jvp = jax.jvp(
        lambda t: model._states(theta["net"], t, COND[0], Z_TRUE[0]),
        (jnp.asarray(tau),),
        (jnp.asarray(1.0),),
    )[1]
    fd = (
        model._states(theta["net"], tau + h, COND[0], Z_TRUE[0])
        - model._states(theta["net"], tau - h, COND[0], Z_TRUE[0])
    ) / (2 * h)
    np.testing.assert_allclose(jvp, fd, rtol=1e-6, atol=1e-10)
    assert model.residuals(theta, Z_TRUE[0], COND[0], 600).shape == (601, 3)


def test_neural_ode_starts_at_nominal_capacity():
    model = NeuralODEModel()
    theta = model.init(jax.random.PRNGKey(0), STATS)
    pred = model.simulate(theta, jnp.zeros(3), COND[0], 600)
    assert pred["Q"].shape == (600,) and abs(float(pred["Q"][0]) - 1.0) < 0.01


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_recurrent_models_ignore_observations_outside_the_context(cell):
    model = RecurrentModel(cell)
    theta = model.init(jax.random.PRNGKey(0), STATS)
    obs = jnp.stack([jnp.asarray(CELLS.capacity[0]), jnp.asarray(CELLS.inefficiency[0])], -1)
    mask = (jnp.arange(600) < 60).astype(float)
    base = model.predict(theta, COND[0], obs, mask)
    changed = model.predict(theta, COND[0], obs.at[60:].set(5.0), mask)
    np.testing.assert_array_equal(base["Q"], changed["Q"])
    # Within the context, the prediction for cycle n uses observations up to n - 1 only.
    later = model.predict(theta, COND[0], obs.at[30].set(5.0), mask)
    np.testing.assert_array_equal(base["Q"][:31], later["Q"][:31])
    assert not np.array_equal(base["Q"][31:], later["Q"][31:])
