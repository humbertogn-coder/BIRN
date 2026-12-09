"""Phase 3 additions: monolithic control network, equivalence, input options, Neural ODEs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import (
    CompartmentNetwork,
    NetworkParameters,
    SolverConfig,
    is_conserved,
    motifs,
    positive,
    simulate,
    topology,
)
from birn.baselines import make_neural_ode_sequence, make_neural_ode_static
from birn.equivalence import to_monolithic
from birn.network import SequenceReactorModel, StaticReactorModel, count_parameters

TIGHT = SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------- monolithic control
def test_random_conversion_network_structure():
    net = motifs.random_conversion_network(16, n_conversions=36, n_catalytic=4, seed=0)
    assert net.n_species == 16 and net.n_reactions == 40
    assert is_conserved(net.stoichiometric_matrix, np.ones(16))
    order = net.reactant_orders.sum(axis=0)
    assert int(np.sum(order == 2)) == 4 and int(np.sum(order == 1)) == 36
    columns = {
        (tuple(net.reactant_orders[:, l]), tuple(net.product_coefficients[:, l]))
        for l in range(net.n_reactions)
    }
    assert len(columns) == net.n_reactions  # no duplicate reactions
    for i in range(16):  # ring backbone: X_i -> X_{i+1}
        assert f"X{i} -> X{(i + 1) % 16}" in net.reaction_names


def test_random_conversion_network_is_deterministic():
    a = motifs.random_conversion_network(8, 12, 2, seed=3)
    b = motifs.random_conversion_network(8, 12, 2, seed=3)
    c = motifs.random_conversion_network(8, 12, 2, seed=4)
    assert a.reaction_names == b.reaction_names
    assert a.reaction_names != c.reaction_names


# ---------------------------------------------------------------------- equivalence
def test_equal_volume_compartments_equal_a_monolithic_network():
    n, volume = 3, 2.0
    network = CompartmentNetwork(
        motifs.memory_motif(),
        n,
        volumes=volume,
        passive_edges=topology.ring(n),
        directed_edges=topology.chain(n, directed=True),
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    params = NetworkParameters(
        rate_constants=jax.random.uniform(keys[0], (n, 6), minval=0.1, maxval=5.0),
        passive_conductance=jax.random.uniform(keys[1], (3, 4), minval=0.1, maxval=1.0),
        directed_conductance=jax.random.uniform(keys[2], (2, 4), minval=0.1, maxval=1.0),
    )
    c0 = jax.random.uniform(keys[3], (n, 4))
    ts = jnp.linspace(0.0, 4.0, 9)
    compartments = simulate(network, params, c0, ts, TIGHT)
    mono_net, mono_params = to_monolithic(network, params)
    assert mono_net.n_species == n * 4 and mono_net.n_compartments == 1
    mono = simulate(mono_net, mono_params, c0.reshape(1, -1), ts, TIGHT)
    np.testing.assert_allclose(
        mono.concentrations.reshape(len(ts), n, 4), compartments.concentrations, atol=1e-10
    )


def test_equivalence_requires_equal_volumes_and_closed_networks():
    params = NetworkParameters(rate_constants=jnp.ones(6))
    unequal = CompartmentNetwork(motifs.memory_motif(), 2, volumes=[1.0, 2.0])
    with pytest.raises(ValueError):
        to_monolithic(unequal, params)
    open_net = CompartmentNetwork(motifs.memory_motif(), 1, throughflow=True)
    with pytest.raises(NotImplementedError):
        to_monolithic(open_net, params)


# ---------------------------------------------------------------------- input options
def test_multi_species_inputs_for_the_monolithic_control():
    net = CompartmentNetwork(motifs.random_conversion_network(16, 36, 4, seed=0), 1)
    inputs = ("X0", "X1", "X2", "X3")
    model = StaticReactorModel(net, n_inputs=10, input_species=inputs, solver=TIGHT)
    params = model.init(jax.random.PRNGKey(0))
    assert params["raw_encoder"].shape == (10, 4)
    c0 = model.initial_concentrations(params, jnp.full(10, 0.5))
    assert float(c0[0, :4].min()) > 0.0
    np.testing.assert_array_equal(c0[0, 4:], 0.0)
    assert model.predict(params, jnp.ones((2, 10))).shape == (2, 1)
    seq = SequenceReactorModel(
        CompartmentNetwork(net.reactions, 1, throughflow=True), n_inputs=1, input_species=inputs
    )
    seq_params = seq.init(jax.random.PRNGKey(1))
    feed = seq.network_parameters(seq_params, jnp.array([0.3])).feed_concentration
    assert float(feed[0, :4].min()) > 0.0 and float(jnp.abs(feed[0, 4:]).max()) == 0.0


def test_input_scale_multiplies_initial_encoder_and_bias():
    net = CompartmentNetwork(motifs.memory_motif(), 4, passive_edges=topology.ring(4))
    base = StaticReactorModel(net, n_inputs=3).init(jax.random.PRNGKey(0))
    scaled = StaticReactorModel(net, n_inputs=3, input_scale=4.0).init(jax.random.PRNGKey(0))
    np.testing.assert_allclose(
        positive(scaled["raw_encoder"]), 4.0 * positive(base["raw_encoder"]), rtol=1e-12
    )
    np.testing.assert_allclose(positive(scaled["raw_input_bias"]), 0.4, rtol=1e-12)
    with pytest.raises(ValueError):
        StaticReactorModel(net, n_inputs=3, input_scale=0.0)


# ---------------------------------------------------------------------- Neural ODE baselines
def test_neural_ode_static_shapes_and_gradients():
    params, apply = make_neural_ode_static(jax.random.PRNGKey(0), 10, 1, state=16, width=16)
    assert count_parameters(params) == (10 * 16 + 16) + (16 * 16 + 16) * 2 + (16 + 1)
    out = apply(params, jnp.ones(10))
    assert out.shape == (1,)
    grads = jax.grad(lambda p: apply(p, jnp.ones(10)).sum())(params)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_neural_ode_sequence_is_causal():
    params, apply = make_neural_ode_sequence(jax.random.PRNGKey(0), 1, 1, state=8, width=8)
    u = jax.random.uniform(jax.random.PRNGKey(1), (10, 1))
    out = apply(params, u)
    altered = apply(params, u.at[6:].set(0.0))
    assert out.shape == (10, 1)
    np.testing.assert_allclose(out[:6], altered[:6], atol=1e-14)


# ---------------------------------------------------------------------- closed-form readout
def test_ridge_fit_matches_scikit_learn_and_has_finite_gradients():
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    from birn.readout import ridge_fit, ridge_predict

    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5))
    x[:, 4] = 3.0  # constant feature
    y = x[:, :1] * 2.0 - x[:, 1:2] + 0.1 * rng.normal(size=(60, 1))
    fit = ridge_fit(jnp.asarray(x), jnp.asarray(y), alpha=1e-3)
    z = StandardScaler().fit_transform(x)
    reference = Ridge(alpha=1e-3 * 60).fit(z, y).predict(z).reshape(y.shape)
    np.testing.assert_allclose(ridge_predict(fit, jnp.asarray(x)), reference, atol=1e-8)

    def loss(features):
        f = ridge_fit(features, jnp.asarray(y), alpha=1e-3)
        return jnp.mean((ridge_predict(f, features) - y) ** 2)

    grad = jax.grad(loss)(jnp.asarray(x))
    assert bool(jnp.all(jnp.isfinite(grad)))


# ---------------------------------------------------------------------- baseline features
def test_baseline_features_are_consistent_with_outputs():
    import equinox as eqx

    from birn.baselines import (
        GRURegressor,
        make_gru,
        make_mlp_features,
        make_neural_ode_sequence,
        make_neural_ode_static,
    )

    key = jax.random.PRNGKey(0)
    u = jax.random.uniform(jax.random.PRNGKey(1), (12, 1))
    gru = GRURegressor(1, 1, 4, key=key)
    np.testing.assert_allclose(
        jax.vmap(gru.readout)(gru.features(u)), gru(u), rtol=1e-12, atol=1e-14
    )
    params, features = make_gru(key, 1, 1, 4, method="features")
    states = features(params, u)
    assert states.shape == (12, 4)
    np.testing.assert_allclose(features(params, u.at[8:].set(0.0))[:8], states[:8], atol=1e-14)

    from birn.baselines import NeuralODEStatic
    from birn.network import TRAINING_SOLVER

    node = NeuralODEStatic(3, 1, 8, 8, 5.0, TRAINING_SOLVER, key=key)
    x = jnp.array([0.2, 0.5, 0.9])
    np.testing.assert_allclose(node.readout(node.features(x)), node(x), rtol=1e-12)
    _, feats = make_neural_ode_static(key, 3, 1, state=8, width=8, method="features")
    assert feats(eqx.partition(node, eqx.is_inexact_array)[0], x).shape == (8,)
    params_seq, feats_seq = make_neural_ode_sequence(key, 1, 1, state=6, width=6, method="features")
    assert feats_seq(params_seq, u).shape == (12, 6)

    mlp_params, mlp_features = make_mlp_features(key, 10, width=16)
    hidden = mlp_features(mlp_params, jnp.ones(10))
    assert hidden.shape == (16,) and float(jnp.max(jnp.abs(hidden))) <= 1.0
