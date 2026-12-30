"""Numerical validation and exact properties of ``birn.physarum`` (float64)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from birn.physarum import adaptation as A
from birn.physarum import network as N
from birn.physarum import tasks as T
from birn.physarum import transport as X
from birn.topology import complete, ring

RNG = np.random.default_rng(0)


def _graph(n=8):
    e = X.small_world(n, 4, 0.2, 0)
    return e, jnp.asarray(X.incidence(e, n)), jnp.asarray(RNG.uniform(0.05, 2.0, len(e)))


def test_hydraulic_balance_and_reference():
    _, b, g = _graph()
    s = RNG.normal(size=8)
    s -= s.mean()
    p = X.hydraulic_potential(b, g, s)
    np.testing.assert_allclose(b.T @ X.edge_flux(b, g, p), s, atol=1e-12)
    assert abs(float(p.mean())) < 1e-12


def test_dynamic_step_balance_positivity_and_maximum_principle():
    _, b, g = _graph()
    lam = jnp.asarray(RNG.uniform(0.1, 1.0, 8))
    x, u = jnp.asarray(RNG.uniform(size=8)), jnp.asarray(RNG.uniform(size=8))
    for scale in (1.0, 1e4):  # stable for stiff conductances
        xn = X.dynamic_step(b, scale * g, lam, x, u)
        assert abs(float(xn.sum() + (lam * xn).sum() - x.sum() - u.sum())) < 1e-9
        assert float(xn.min()) > 0
        y = X.dynamic_step(b, scale * g, lam, x, 0 * u)
        assert float(y.max()) <= float(x.max())


def test_conductance_step_exact_for_frozen_flux_and_beta_zero():
    d, f, al, be = 0.3, 0.7, 0.4, 0.2
    ref = solve_ivp(lambda t, y: al * f - be * (y - 0.01), (0, 3), [d], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(A.conductance_step(d, f, al, be, 0.01, 3.0), ref.y[0, -1], atol=1e-9)
    np.testing.assert_allclose(A.conductance_step(d, f, al, 0.0, 0.01, 3.0), d + al * f * 3.0)
    g0 = jax.grad(lambda z: A.phi1(z))(0.0)
    np.testing.assert_allclose(g0, -0.5, atol=1e-6)


def test_coupled_step_converges_first_order_to_reference():
    e, b, g = _graph()
    lam, u = jnp.full(8, 0.5), jnp.asarray(RNG.normal(size=8))
    al, be, k = 0.3, 0.2, 0.3
    bn, un, ne = np.asarray(b), np.asarray(u), len(e)

    def rhs(t, y):
        x, d = y[:8], y[8:]
        j = d * (bn @ x)
        return np.concatenate([un - 0.5 * x - bn.T @ j, al * j**2 / (k**2 + j**2) - be * d])

    ref = solve_ivp(rhs, (0, 4), np.concatenate([np.zeros(8), g]), rtol=1e-11, atol=1e-12)
    err = []
    for m in (40, 80, 160):
        x, d = jnp.zeros(8), g
        for _ in range(m):
            x = X.dynamic_step(b, d, lam, x, u, 4 / m)
            d = A.conductance_step(
                d, A.reinforcement("hill", X.edge_flux(b, d, x), k), al, be, 0.0, 4 / m
            )
        err.append(float(np.abs(np.concatenate([x, d]) - ref.y[:, -1]).max()))
    assert ne == len(d)
    orders = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert np.all((orders > 0.85) & (orders < 1.2)), (err, orders)


@pytest.mark.parametrize("law", ["hill", "saturating", "hebb"])
def test_bounds_causality_gradients(law):
    m = N.physarum(5, 6, complete(6), law=law, readout="xD")
    p = {"core": m.init(jax.random.PRNGKey(0))}
    p["head"] = N.head_init(jax.random.PRNGKey(1), m.info["features"], 5)
    u = jnp.asarray(RNG.normal(size=(30, 5)) * 5)
    _, (s, y) = N.rollout(m, p, u)
    top = N.D_MIN + jnp.maximum(
        jax.nn.softplus(p["core"]["dmax"]), jax.nn.softplus(p["core"]["d0"])
    )
    assert float(s["D"].min()) >= N.D_MIN
    assert bool(jnp.all(s["D"] <= top + 1e-12))
    y2 = N.rollout(m, p, u.at[20:].set(7.0))[1][1]
    np.testing.assert_array_equal(y[:20], y2[:20])
    f = lambda q: jnp.sum(N.rollout(m, q, u)[1][1] ** 2)  # noqa: E731
    g = jax.grad(f)(p)
    v = jax.tree_util.tree_map(lambda a: jnp.asarray(RNG.normal(size=a.shape)), p)
    h = 1e-6
    fd = (
        f(jax.tree_util.tree_map(lambda a, c: a + h * c, p, v))
        - f(jax.tree_util.tree_map(lambda a, c: a - h * c, p, v))
    ) / (2 * h)
    ad = sum(jnp.vdot(a, c) for a, c in zip(*map(jax.tree_util.tree_leaves, (g, v)), strict=True))
    np.testing.assert_allclose(ad, fd, rtol=1e-5)


def test_sign_blindness_of_conductances():
    """Without encoder bias, D depends on the input only up to a global sign."""
    m = N.physarum(5, 6, complete(6))
    c = m.init(jax.random.PRNGKey(0)) | {"b_in": jnp.zeros(6)}
    p = {"core": c, "head": N.head_init(jax.random.PRNGKey(1), 6, 5)}
    u = jnp.asarray(RNG.normal(size=(20, 5)))
    a, b = N.rollout(m, p, u)[0], N.rollout(m, p, -u)[0]
    np.testing.assert_allclose(a["D"], b["D"], atol=1e-13)
    np.testing.assert_allclose(a["x"], -b["x"], atol=1e-13)


def test_structure_forgets_exactly_at_beta_without_flux():
    d = 0.8
    for _ in range(50):
        d = A.conductance_step(d, 0.0, 0.3, 0.04, 0.01)
    np.testing.assert_allclose(d, 0.01 + 0.79 * np.exp(-0.04 * 50), rtol=1e-12)


def test_sustained_flux_latch():
    """dD/dt = alpha H(D Delta) - beta D is bistable iff (alpha / beta) Delta > 2 K."""
    al, be, k = 0.2, 0.1, 0.5

    def final(d, delta):
        for _ in range(20000):
            d = A.conductance_step(d, A.reinforcement("hill", d * delta, k), al, be, 0.0, 0.1)
        return float(d)

    root = lambda dl, s: (al / be + s * np.sqrt((al / be) ** 2 - 4 * k**2 / dl**2)) / 2  # noqa: E731
    lo, hi = root(1.0, -1), root(1.0, 1)
    np.testing.assert_allclose(final(1.05 * lo, 1.0), hi, rtol=1e-6)
    assert final(0.95 * lo, 1.0) < 1e-6
    assert final(1.9, 0.45) < 1e-6  # (alpha/beta) Delta = 0.9 < 2K = 1: no latch


def hand_built_recall(eps, seed=0, d=8, n_pairs=3):
    """Dual-rail Physarum network with no training vs the Hebbian matrix memory."""
    rng = np.random.default_rng(seed)
    keys, vals = rng.choice([-1.0, 1.0], (n_pairs, d)), rng.choice([-1.0, 1.0], n_pairs)
    n = 2 * d + 1
    edges = np.array([(i, 2 * d) for i in range(2 * d)])
    b = jnp.asarray(X.incidence(edges, n))
    lam = jnp.asarray(np.r_[np.full(2 * d, 1e10), 1e5])  # stiff sources; value node free at query
    dcond = jnp.full(2 * d, 1.0)
    for key, v in zip(keys, vals, strict=True):
        u = lam * jnp.asarray(np.r_[key, -key, v])
        x = X.dynamic_step(b, dcond, lam, jnp.zeros(n), u)
        dcond = A.conductance_step(
            dcond, A.reinforcement("power", X.edge_flux(b, dcond, x)), eps, 0.0
        )
    queries = rng.choice([-1.0, 1.0], (200, d))
    out = jax.vmap(
        lambda q: X.dynamic_step(
            b, dcond, lam, jnp.zeros(n), lam * jnp.concatenate([q, -q, jnp.zeros(1)])
        )[-1]
    )(jnp.asarray(queries))
    hebb = queries @ (vals @ keys)
    return np.asarray(out) * 1e5 / (-4 * eps), hebb


def test_dual_rail_physarum_is_a_hebbian_memory():
    err = []
    for eps in (1e-3, 1e-4):
        got, hebb = hand_built_recall(eps)
        err.append(np.abs(got - hebb).max())
    assert err[1] < 0.05
    assert err[1] < err[0]


def test_generators():
    tr, te = T.key_pools()
    assert not {tuple(k) for k in tr} & {tuple(k) for k in te}
    u, y = T.association(np.random.default_rng(0), te, 16, delay=5, pad=3)
    for i in range(16):
        w = {tuple(u[i, t, :8]): u[i, t, 8] for t in range(3, 7)}
        assert [w[tuple(u[i, t, :8])] for t in range(-4, 0)] == list(y[i])
    assert np.all(u[:, -4:, 8] == 0)
    u, y, since, _ = T.switching(np.random.default_rng(0), 256)
    r = T.rls_predict(u)
    assert np.mean((r - y)[since > 12] ** 2) < 0.1 < np.mean((r - y)[since == 0] ** 2)
    np.testing.assert_allclose(u[:, 1:, 6], y[:, :-1])


@pytest.mark.parametrize("make", [N.gru, N.hebbian, N.fast_weights])
def test_baselines_are_causal(make):
    m = make(4, 5)
    p = {"core": m.init(jax.random.PRNGKey(0)), "head": N.head_init(jax.random.PRNGKey(1), 5, 4)}
    u = jnp.asarray(RNG.normal(size=(12, 4)))
    a, b = (N.rollout(m, p, v)[1][1] for v in (u, u.at[8:].set(0.0)))
    np.testing.assert_array_equal(a[:8], b[:8])
    assert ring(5).shape == (5, 2)
