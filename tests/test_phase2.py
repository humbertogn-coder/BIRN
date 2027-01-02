"""Phase 2 building blocks: metrics, encodings, tasks, models, training, baselines."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import CompartmentNetwork, SolverConfig, motifs, topology
from birn.baselines import lagged_inputs, make_gru, make_mlp
from birn.encoding import fit_min_max, split_signed
from birn.metrics import (
    accuracy_from_logits,
    binary_cross_entropy_with_logits,
    mse,
    nrmse,
    r2_score,
)
from birn.network import SequenceReactorModel, StaticReactorModel, count_parameters
from birn.tasks import delay_task, friedman1, narma10, xor_checkerboard
from birn.training import TrainingConfig, fit

TIGHT = SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------- metrics and encoding
def test_regression_metrics_reference_values():
    y = jnp.array([1.0, 2.0, 3.0, 4.0])
    assert float(mse(y, y + 1.0)) == pytest.approx(1.0)
    assert float(nrmse(y, jnp.full(4, y.mean()))) == pytest.approx(1.0)
    assert float(r2_score(y, y)) == pytest.approx(1.0)
    assert float(r2_score(y, jnp.full(4, y.mean()))) == pytest.approx(0.0)


def test_classification_metrics_and_stability():
    labels = jnp.array([1.0, 0.0, 1.0, 0.0])
    logits = jnp.array([3.0, -2.0, -1.0, 500.0])
    assert float(accuracy_from_logits(labels, logits)) == pytest.approx(0.5)
    bce = binary_cross_entropy_with_logits(labels, logits)
    assert np.isfinite(float(bce))
    p = jax.nn.sigmoid(jnp.array([3.0, -2.0, -1.0]))
    reference = -np.mean(np.log([p[0], 1 - p[1], p[2]]))
    three = binary_cross_entropy_with_logits(labels[:3], logits[:3])
    assert float(three) == pytest.approx(reference, rel=1e-12)


def test_metrics_refuse_silent_broadcasting():
    """Regression test for D-0022: (n,) predictions against (n, 1) targets."""
    with pytest.raises(ValueError, match="Shape mismatch"):
        nrmse(jnp.ones((5, 1)), jnp.ones(5))
    with pytest.raises(ValueError, match="Shape mismatch"):
        accuracy_from_logits(jnp.ones((5, 1)), jnp.ones(5))


def test_ridge_on_lags_solves_the_delay_task():
    from sklearn.linear_model import Ridge

    u, y, _ = delay_task(2000, delay=3, seed=1)
    ut, yt, _ = delay_task(500, delay=3, seed=2)
    reg = Ridge(alpha=1.0).fit(lagged_inputs(u, 10)[10:], y[10:])
    pred = reg.predict(lagged_inputs(ut, 10)).reshape(yt.shape)
    assert float(nrmse(yt[10:], pred[10:])) < 0.05


def test_split_signed_and_train_only_scaling():
    np.testing.assert_allclose(split_signed(jnp.array([1.5, -2.0])), [1.5, 0.0, 0.0, 2.0])
    scaling = fit_min_max(np.array([[0.0, 10.0], [2.0, 20.0]]))
    np.testing.assert_allclose(scaling.transform([[4.0, 15.0]]), [[2.0, 0.5]])  # not clipped


# ---------------------------------------------------------------------- tasks
def test_xor_labels_follow_the_checkerboard():
    x, y = xor_checkerboard(1000, seed=0)
    assert x.min() >= 0 and x.max() <= 1
    expected = ((x[:, 0] > 0.5) ^ (x[:, 1] > 0.5)).astype(float)
    np.testing.assert_array_equal(y[:, 0], expected)


def test_delay_targets_are_shifted_inputs():
    u, y, warmup = delay_task(50, delay=3, seed=0)
    assert warmup == 3
    np.testing.assert_array_equal(y[3:, 0], u[:-3, 0])


def test_narma10_matches_an_independent_recursion():
    u, y, warmup = narma10(200, seed=4)
    s = np.zeros(201)
    for t in range(200):
        window = s[max(0, t - 9) : t + 1]
        s[t + 1] = (
            0.3 * s[t]
            + 0.05 * s[t] * np.sum(window)
            + 1.5 * (u[t - 9, 0] if t >= 9 else 0.0) * u[t, 0]
            + 0.1
        )
    np.testing.assert_allclose(y[:, 0], s[1:], rtol=1e-14)
    assert warmup == 10 and u.min() >= 0 and u.max() <= 0.5


def test_friedman1_shapes_and_range():
    x, y = friedman1(64, seed=0)
    assert x.shape == (64, 10) and y.shape == (64, 1)
    assert x.min() >= 0 and x.max() <= 1


def test_lagged_inputs():
    u = np.arange(1.0, 6.0)[:, None]
    np.testing.assert_array_equal(lagged_inputs(u, 3)[3], [4.0, 3.0, 2.0])
    np.testing.assert_array_equal(lagged_inputs(u, 3)[0], [1.0, 0.0, 0.0])


# ---------------------------------------------------------------------- static reactor model
def _static(motif, solver=TIGHT, n_inputs=2):
    network = CompartmentNetwork(motif, 4, passive_edges=topology.ring(4))
    return StaticReactorModel(network, n_inputs=n_inputs, solver=solver)


def test_static_model_shapes_parameters_and_nonnegative_initial_state():
    model = _static(motifs.memory_motif())
    params = model.init(jax.random.PRNGKey(0))
    # 4x6 rates + 4x4 passive + 2x4 encoder + 4 bias + (16 + 1) readout
    assert count_parameters(params) == 24 + 16 + 8 + 4 + 17
    x = jnp.array([[0.2, 0.9], [0.0, 0.0], [1.0, 1.0]])
    assert model.predict(params, x).shape == (3, 1)
    c0 = model.initial_concentrations(params, x[0])
    assert float(c0.min()) >= 0.0 and c0.shape == (4, 4)


def test_linear_motif_model_is_affine_and_nonlinear_motif_is_not():
    """Final concentrations are affine in x for the linear motif only.

    Measured on the features (final concentrations), relative to their magnitude. At the
    default initialization the nonlinear motif is only weakly nonlinear (observed relative
    gaps 2.7e-4 to 5.9e-4 for seeds 1-3, docs/STATUS.md), hence the 1e-5 threshold.
    """
    x1, x2 = jnp.array([0.1, 0.8]), jnp.array([0.9, 0.3])
    gaps = {}
    for name, motif in (
        ("linear", motifs.memory_motif_linear()),
        ("nonlinear", motifs.memory_motif()),
    ):
        model = _static(motif)
        params = model.init(jax.random.PRNGKey(1))

        def features(x, model=model, params=params):
            return model.final_concentrations(params, x)

        mix = features(0.3 * x1 + 0.7 * x2)
        combo = 0.3 * features(x1) + 0.7 * features(x2)
        gaps[name] = float(jnp.max(jnp.abs(mix - combo)) / jnp.max(jnp.abs(combo)))
    assert gaps["linear"] < 1e-10
    assert gaps["nonlinear"] > 1e-5


def test_static_model_gradients_are_finite():
    model = _static(motifs.memory_motif())
    params = model.init(jax.random.PRNGKey(2))
    x = jnp.array([[0.2, 0.9], [0.7, 0.1]])
    grads = jax.grad(lambda p: jnp.sum(model.predict(p, x) ** 2))(params)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_failed_solve_becomes_nan_instead_of_silent_output():
    failing = SolverConfig(method="tsit5", max_steps=2, throw=False)
    model = _static(motifs.memory_motif(), solver=failing)
    params = model.init(jax.random.PRNGKey(0))
    assert bool(jnp.all(jnp.isnan(model.apply(params, jnp.array([0.5, 0.5])))))


def test_static_model_rejects_open_networks():
    network = CompartmentNetwork(motifs.memory_motif(), 2, throughflow=True)
    with pytest.raises(ValueError):
        StaticReactorModel(network, n_inputs=1)


# ---------------------------------------------------------------------- sequence reactor model
def _sequence(solver=TIGHT):
    network = CompartmentNetwork(
        motifs.memory_motif(), 3, directed_edges=topology.chain(3, directed=True), throughflow=True
    )
    return SequenceReactorModel(network, n_inputs=1, solver=solver)


def test_sequence_model_is_causal():
    model = _sequence()
    params = model.init(jax.random.PRNGKey(0))
    u = jax.random.uniform(jax.random.PRNGKey(1), (12, 1))
    altered = u.at[8:].set(0.9)
    out, conc = model.apply(params, u)
    out_altered, _ = model.apply(params, altered)
    assert out.shape == (12, 1) and conc.shape == (12, 3, 4)
    np.testing.assert_allclose(out[:8], out_altered[:8], atol=1e-14)
    assert float(jnp.max(jnp.abs(out[8:] - out_altered[8:]))) > 1e-6


def test_sequence_model_constant_input_reaches_steady_state():
    model = _sequence()
    params = model.init(jax.random.PRNGKey(3))
    _, conc = model.apply(params, jnp.full((200, 1), 0.5))
    assert float(jnp.max(jnp.abs(conc[-1] - conc[-2]))) < 1e-8
    assert float(conc.min()) >= -1e-10


def test_sequence_model_training_solver_agrees_with_tight_solver():
    params = _sequence().init(jax.random.PRNGKey(4))
    u = jax.random.uniform(jax.random.PRNGKey(5), (30, 1))
    tight, _ = _sequence(TIGHT).apply(params, u)
    default_model = SequenceReactorModel(_sequence().network, n_inputs=1)
    trained, _ = default_model.apply(params, u)
    np.testing.assert_allclose(trained, tight, atol=1e-5)


# ---------------------------------------------------------------------- training loop and baselines
def test_fit_reduces_loss_and_returns_best_validation_parameters():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(128, 3)))
    w_true = jnp.array([[1.0], [-2.0], [0.5]])
    y = x @ w_true

    def loss(params, batch):
        return jnp.mean((batch[0] @ params["w"] - batch[1]) ** 2)

    result = fit(
        loss,
        {"w": jnp.zeros((3, 1))},
        (x, y),
        TrainingConfig(steps=400, learning_rate=5e-2, batch_size=32, eval_every=20),
        validation_fn=lambda p: loss(p, (x, y)),
    )
    assert not result.failed
    assert result.best_validation == min(result.history["validation"])
    np.testing.assert_allclose(result.params["w"], w_true, atol=1e-2)


def test_fit_stops_and_flags_non_finite_loss():
    def loss(params, batch):
        return jnp.where(params["a"] > 0.5, jnp.nan, (params["a"] - 2.0) ** 2) + 0 * batch.sum()

    result = fit(
        loss, {"a": jnp.array(0.0)}, jnp.zeros((4, 1)), TrainingConfig(steps=200, learning_rate=0.1)
    )
    assert result.failed
    assert float(result.params["a"]) <= 0.5


def test_baseline_shapes_and_gru_causality():
    params, apply = make_mlp(jax.random.PRNGKey(0), 3, 1, width=8)
    assert apply(params, jnp.ones(3)).shape == (1,)
    gru_params, gru = make_gru(jax.random.PRNGKey(1), 1, 1, hidden=4)
    u = jax.random.uniform(jax.random.PRNGKey(2), (10, 1))
    out = gru(gru_params, u)
    out_altered = gru(gru_params, u.at[6:].set(0.0))
    assert out.shape == (10, 1)
    np.testing.assert_allclose(out[:6], out_altered[:6], atol=1e-14)
