"""Tests for BIRN-Hybrid: closed forms, mathematical equivalences, gradients, models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from birn.hybrid import kinetics as K
from birn.hybrid import models as M
from birn.hybrid import problems as P
from birn.hybrid import train as T


def _ode_end(f, y0):
    return solve_ivp(f, (0, 1), y0, rtol=1e-10, atol=1e-12).y[:, -1]


@pytest.mark.parametrize("c", [0.05, 0.7, 3.0])
def test_closed_forms_match_ode(c):
    assert float(K.second_order(c, 0.8)) == pytest.approx(
        _ode_end(lambda t, y: [-0.8 * y[0] ** 2], [c])[0], rel=1e-6
    )
    assert float(K.general_order(c, 0.8, 3.0)) == pytest.approx(
        _ode_end(lambda t, y: [-0.8 * y[0] ** 3], [c])[0], rel=1e-6
    )
    assert float(K.autocatalytic(c, 1.3, 1.0)) == pytest.approx(
        _ode_end(lambda t, y: [-y[0] * y[1], y[0] * y[1]], [1.3, c])[1], rel=1e-6
    )
    k1, k2 = 0.5, 2.0
    assert float(K.competitive(c, k2 / k1, 1 - np.exp(-k1))) == pytest.approx(
        _ode_end(lambda t, y: [-k1 * y[0] - k2 * y[0] ** 2, k1 * y[0]], [c, 0])[1], rel=1e-6
    )
    for a, b in ((c, 0.4), (0.5, 0.5)):
        ref = _ode_end(lambda t, y, a=a, b=b: [1.7 * (a - y[0]) * (b - y[0]) - 0.3 * y[0]], [0])
        assert float(K.bimolecular(a, b, 1.7, 0.3)) == pytest.approx(ref[0], rel=1e-6)


def test_exact_equivalences_with_known_functions():
    x = jnp.linspace(-5, 5, 201)
    # second-order odd extension == softsign (alpha = 1) and trainable softsign
    np.testing.assert_allclose(K.signed("second_order", x, 1.0), x / (1 + jnp.abs(x)), atol=1e-7)
    np.testing.assert_allclose(
        K.signed("second_order", x, 0.3), x / (1 + 0.3 * jnp.abs(x)), atol=1e-7
    )
    # Michaelis-Menten v = Vmax c / (Km + c) = (Vmax / Km) * second_order(c, 1 / Km)
    c = jnp.linspace(0, 10, 101)
    np.testing.assert_allclose(
        2.0 * c / (0.5 + c), (2.0 / 0.5) * K.second_order(c, 1 / 0.5), rtol=1e-6
    )
    # general order: n = 2 -> second order; n = 3 -> ISRU x / sqrt(1 + 2 alpha x^2)
    np.testing.assert_allclose(
        K.signed("general_order", x, 0.7, 2.0), K.signed("second_order", x, 0.7), atol=1e-6
    )
    np.testing.assert_allclose(
        K.signed("general_order", x, 0.7, 3.0), x / jnp.sqrt(1 + 2 * 0.7 * x**2), atol=1e-6
    )
    # inhibition is a rational function of degree (1, 2)
    np.testing.assert_allclose(K.inhibition(c, 0.4, 0.2), c / (1 + 0.4 * c + 0.2 * c**2), rtol=1e-7)
    # competitive (first-order product) is a scaled symmetric logarithm
    np.testing.assert_allclose(
        K.signed("competitive", x, 2.0, 0.5), jnp.sign(x) * jnp.log1p(jnp.abs(x)) / 2.0, atol=1e-6
    )


def test_first_order_network_is_affine():
    init, apply, _ = M.build("chem_first", 3, 8)
    p = init(jax.random.PRNGKey(0))
    jac = jax.vmap(jax.grad(lambda x: apply(p, x[None])[0]))(
        jax.random.normal(jax.random.PRNGKey(1), (20, 3))
    )
    np.testing.assert_allclose(jac, jnp.broadcast_to(jac[0], jac.shape), atol=1e-5)


def test_interaction_limits():
    a, b = jnp.array([0.9, 0.2, 1.5]), jnp.array([0.4, 0.8, 1.5])
    # slow forward reaction -> product kf * a * b
    np.testing.assert_allclose(K.bimolecular(a, b, 1e-4, 1e-9) / 1e-4, a * b, rtol=1e-3)
    # fast, irreversible -> min(a, b); fast reversible -> equilibrium
    np.testing.assert_allclose(K.bimolecular(a, b, 1e4, 1e-6), jnp.minimum(a, b), rtol=1e-3)
    np.testing.assert_allclose(
        K.bimolecular(a, b, 300.0, 30.0), K.equilibrium(a, b, 10.0), rtol=1e-4
    )
    # for a = b the approach to min(a, b) is a - sqrt(a / K)
    np.testing.assert_allclose(K.equilibrium(a, b, 1e8), jnp.minimum(a, b), rtol=2e-4)
    # catalytic gate and competitive binding (divisive normalisation)
    np.testing.assert_allclose(K.catalytic(a, b, 1.0), a * (1 - jnp.exp(-b)), rtol=1e-6)
    np.testing.assert_allclose(K.competitive_binding(a, b, 1.0, 1.0), a / (1 + a + b), rtol=1e-6)


@pytest.mark.parametrize(
    "kind",
    [
        "chem2",
        "chem2_softplus",
        "chem2_split",
        "chem_order",
        "chem_inhib",
        "chem_auto",
        "chem_comp",
        "chem_mix",
        "rational",
        "poly",
        "mix_conv",
        "softsign",
    ],
)
def test_activation_gradients_are_finite(kind):
    p = M.act_init(kind, 5)
    x = jnp.array([-1e3, -2.0, -1e-6, 0.0, 1e-6, 2.0, 1e3])[:, None] * jnp.ones((1, 5))
    g = jax.grad(lambda x: jnp.sum(M.act_apply(kind, p, x)))(x)
    gp = jax.grad(lambda p: jnp.sum(M.act_apply(kind, p, x)))(p) if p else {}
    assert np.all(np.isfinite(np.asarray(g)))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree_util.tree_leaves(gp))
    # odd extensions keep a nonzero slope at 0; the split extension uses relu (slope 0 at
    # exactly 0 by convention) and the softplus extension is not odd
    if kind.startswith("chem") and kind not in ("chem2_softplus", "chem2_split"):
        g0 = jax.grad(lambda x: jnp.sum(M.act_apply(kind, p, x)))(jnp.zeros((1, 5)))
        assert np.all(np.asarray(g0) > 0)


@pytest.mark.parametrize("kind", M.INTERACTIONS)
def test_interaction_gradients_are_finite(kind):
    p = M.int_init(kind, 6)
    h = jax.random.normal(jax.random.PRNGKey(0), (4, 6)) * 5
    h = h.at[0].set(0.0)
    out = M.int_apply(kind, p, h)
    assert out.shape == (4, M.int_out_factor(kind) * 6)
    g = jax.grad(lambda h: jnp.sum(M.int_apply(kind, p, h)))(h)
    assert np.all(np.isfinite(np.asarray(g)))


def test_models_budget_and_residual_start():
    for name in M.ALL_MODELS:
        w, n = M.width_for_budget(name, 4, 1200)
        assert abs(n - 1200) / 1200 < 0.1, (name, w, n)
        init, apply, _ = M.build(name, 4, w)
        p = init(jax.random.PRNGKey(0))
        assert M.count_params(p) == n
        assert apply(p, jnp.ones((3, 4))).shape == (3,)
    # residual blocks start as the plain network: branch parameters do not matter at lambda=0
    init, apply, aux = M.build("res_chem", 3, 8)
    p = init(jax.random.PRNGKey(0))
    q = dict(p, ra=jax.tree_util.tree_map(lambda v: v + 1.0, p["ra"]))
    x = jnp.ones((2, 3))
    np.testing.assert_allclose(apply(p, x), apply(q, x))
    assert float(aux(p, x)["contribution_ratio"]) == 0.0
    g = jax.grad(lambda p: jnp.sum(apply(p, x) ** 2))(p)
    assert float(jnp.abs(g["lam"])) > 0  # lambda receives a gradient at zero


def test_trainer_reduces_validation_loss():
    prob = P.PROBLEMS["rational"]
    rng = np.random.default_rng(0)
    x, y = prob.sample(300, rng)
    x = ((x - x.mean(0)) / x.std(0)).astype(np.float32)
    y = ((y - y.mean()) / y.std()).astype(np.float32)
    init, apply, _ = M.build("chem2", 2, 8)
    runner, _ = T.make_runner(init, apply, 400)
    out = runner(
        jnp.stack([jax.random.PRNGKey(0)]),
        jnp.array([1e-2]),
        jnp.array([0]),
        jnp.arange(200)[None],
        jnp.arange(100)[None],
        jnp.array([200]),
        jnp.array([100]),
        jnp.asarray(x[:200]),
        jnp.asarray(y[None, :200]),
        jnp.asarray(x[200:]),
        jnp.asarray(y[None, 200:]),
    )
    assert float(out[1][0]) < 0.2 and np.all(np.diff(np.asarray(out[3][0])) < 1.0)


def test_problems_are_finite_and_ood_is_outside():
    rng = np.random.default_rng(0)
    for p in P.PROBLEMS.values():
        _, y = p.sample(500, rng)
        xo, yo = p.sample(500, rng, "ood")
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(yo))
        assert xo[:, p.ood_var].min() >= p.highs[p.ood_var] - 1e-12


def test_summary_decision_rule():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "benchmarks" / "hybrid" / "hybrid_summary.py"
    spec = importlib.util.spec_from_file_location("hybrid_summary_t", path)
    summ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summ)
    base = np.array([1.0, 2.0, 1.5, 1.2, 0.8])
    assert summ.compare(0.8 * base, base)["win"]
    assert not summ.compare(0.95 * base, base)["win"]
    mixed = 0.8 * base
    mixed[:2] = base[:2] * 1.01  # only 3 of 5 seeds better
    assert not summ.compare(mixed, base)["win"]
    assert summ.compare(1.2 * base, base)["loss"]
