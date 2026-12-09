"""BIRN-Physics Li-metal model, synthetic generator and forecasting baseline."""

import jax
import jax.numpy as jnp
import numpy as np

from birn import SolverConfig, is_conserved
from birn.baselines import make_gru_forecaster
from birn.physics import LI_METAL_SPECIES, LiMetalCycleModel, li_metal_reactions
from birn.synthetic_li_metal import LiMetalMechanism, simulate_cells

TIGHT = SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)
IDX = {name: i for i, name in enumerate(LI_METAL_SPECIES)}


def _weights(*names):
    w = np.zeros(len(LI_METAL_SPECIES))
    for name in names:
        w[IDX[name]] = 1.0
    return w


def test_mechanism_conservation_laws():
    s = li_metal_reactions().stoichiometric_matrix
    for moiety in (("L", "S", "D"), ("B", "Pv"), ("E", "X"), ("J",)):
        assert is_conserved(s, _weights(*moiety))
    assert not is_conserved(s, _weights("L"))


def test_cycle_model_charge_accounting_and_ranges():
    model = LiMetalCycleModel(solver=TIGHT)
    params = model.init(jax.random.PRNGKey(0))
    ce, states = model.simulate(params, jnp.array([0.2, -0.1]), 2.0, 40)
    assert ce.shape == (40,) and states.shape == (40, 8)
    assert float(ce.min()) > 0.0 and float(ce.max()) < 1.0
    assert float(states.min()) >= -1e-10
    # Each cycle plates 1 unit: what is not stripped went to SEI or dead lithium.
    consumed = states[:, IDX["S"]] + states[:, IDX["D"]]
    previous = jnp.concatenate([jnp.zeros(1), consumed[:-1]])
    np.testing.assert_allclose(consumed - previous, 1.0 - ce, atol=1e-9)
    np.testing.assert_allclose(
        states[:, IDX["B"]] + states[:, IDX["Pv"]], jnp.exp(params["log_sites"]), rtol=1e-9
    )
    np.testing.assert_allclose(states[:, IDX["E"]] + states[:, IDX["X"]], np.exp(-0.1), rtol=1e-9)
    np.testing.assert_allclose(states[:, IDX["J"]], 2.0, rtol=1e-12)


def test_cycle_model_latents_and_gradients():
    model = LiMetalCycleModel()
    params = model.init(jax.random.PRNGKey(1), jitter=0.0)
    base, _ = model.simulate(params, jnp.zeros(2), 1.0, 30)
    more_isolation, _ = model.simulate(params, jnp.array([1.0, 0.0]), 1.0, 30)
    assert float(jnp.mean(more_isolation)) < float(jnp.mean(base))

    def loss(p, z):
        return jnp.sum((1.0 - model.simulate(p, z, 1.5, 30)[0]) ** 2)

    grads = jax.grad(loss, argnums=(0, 1))(params, jnp.zeros(2))
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)
    assert all(float(jnp.max(jnp.abs(g))) > 0 for g in leaves)


def test_generator_is_deterministic_and_plausible():
    mechanism = LiMetalMechanism()
    a = simulate_cells(mechanism, [0.5, 1.0, 2.0], 120, seed=3)
    b = simulate_cells(mechanism, [0.5, 1.0, 2.0], 120, seed=3)
    np.testing.assert_array_equal(a.ce, b.ce)
    assert a.ce.shape == (3, 120)
    assert np.all(np.diff(a.sei, axis=1) >= 0)  # SEI only grows
    assert np.all(np.diff(a.electrolyte, axis=1) <= 0)  # electrolyte only depletes
    assert a.ce[:, 0].mean() < a.ce[:, 15].mean()  # formation: CE rises early
    assert a.ce[2, -20:].mean() < a.ce[0, -20:].mean()  # high current degrades faster
    noiseless = simulate_cells(LiMetalMechanism(noise=0.0, cell_sigma=0.0), [1.0], 50, seed=0)
    charge = np.diff(np.concatenate([[0.0], noiseless.sei[0] + noiseless.dead[0]]))
    np.testing.assert_allclose(1.0 - noiseless.ce[0], charge, atol=1e-12)


def test_gru_forecaster_uses_only_the_observed_prefix():
    params, apply = make_gru_forecaster(jax.random.PRNGKey(0), n_controls=1, hidden=8)
    observed = jax.random.uniform(jax.random.PRNGKey(1), (10,))
    controls = jnp.array([0.7])
    out = apply(params, observed, controls, 30)
    assert out.shape == (30,)
    # Predictions for steps 1..k depend only on observations 1..k-1 (causal one-step-ahead).
    changed = apply(params, observed.at[6:].set(0.0), controls, 30)
    np.testing.assert_allclose(out[:7], changed[:7], atol=1e-14)
    assert float(jnp.max(jnp.abs(out[7:] - changed[7:]))) > 1e-8


def test_full_cell_fade_model_invariants_and_behaviour():
    from birn.physics import FADE_SPECIES, FullCellFadeModel, fade_reactions

    s = fade_reactions().stoichiometric_matrix
    index = {name: i for i, name in enumerate(FADE_SPECIES)}

    def weights(*names):
        w = np.zeros(len(FADE_SPECIES))
        for name in names:
            w[index[name]] = 1.0
        return w

    for moiety in (("A", "I", "N"), ("E", "X"), ("J",)):
        assert is_conserved(s, weights(*moiety))
    model = FullCellFadeModel(solver=TIGHT)
    params = model.init(jax.random.PRNGKey(0))
    capacity, states = model.simulate(params, jnp.zeros(3), 1.0, 400)
    assert capacity.shape == (400,) and states.shape == (400, 6)
    total = states[:, index["A"]] + states[:, index["I"]] + states[:, index["N"]]
    np.testing.assert_allclose(total, 1.0 + np.exp(params["log_reserve"]), rtol=1e-9)
    np.testing.assert_allclose(states[:, index["E"]] + states[:, index["X"]], 1.0, rtol=1e-9)
    assert float(capacity[-1]) < float(capacity[50]) < 1.05
    # Fade accelerates late (knee): later 100-cycle loss exceeds the earlier one.
    assert float(capacity[199] - capacity[299]) > float(capacity[99] - capacity[199])
    faster, _ = model.simulate(params, jnp.array([0.0, 0.5, 0.0]), 1.0, 400)
    higher_rate, _ = model.simulate(params, jnp.zeros(3), 2.5, 400)
    assert float(faster[-1]) < float(capacity[-1]) and float(higher_rate[-1]) < float(capacity[-1])
    grads = jax.grad(lambda p, z: jnp.sum(model.simulate(p, z, 1.0, 100)[0]), argnums=(0, 1))(
        params, jnp.zeros(3)
    )
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
