"""Electrochemical reactor models: balances, signs, limits, convergence, causality."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from birn.electrochem import capacity as Q
from birn.electrochem import data as D
from birn.electrochem import states as S
from birn.electrochem import voltage as V

CELLS = {"A": {"Qnom_mAh": "10", "CC_charge_C": "0.2", "group": "G2"}}
CELLS["B"] = CELLS["A"] | {"group": "G1", "CC_charge_C": "0.5"}
FULL = V.Spec("e0", ("B", "C", "S", "P8"), True, "learned", True, True)
ALL = [
    V.Spec(),
    V.Spec("basic", ("B", "C", "S"), implicit=True),
    V.Spec("e0", (), kinetics="fixed"),
    V.Spec("e0", (), kinetics="fixed", knots=9),
    V.Spec("spline", knots=8, cross=True),
    FULL,
]


def _trace(n=40, cur=-10.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.r_[0, np.cumsum(rng.uniform(5, 60, n - 1))]
    i = cur * (1 + 0.3 * np.sin(t / 200))
    return np.c_[t, i, 4.2 - t / t[-1]]


def _batch(**kw):
    tr = {("A", 20): _trace(40, **kw), ("B", 100): _trace(33, seed=1, **kw)}
    return D.make_batch(tr, CELLS), tr


def test_charge_balance_and_current_sign():
    b, tr = _batch()
    t, i, _ = tr["A", 20].T
    np.testing.assert_allclose(b["x"][0, 39], -np.trapezoid(i, t) / 3600 / 10, rtol=1e-13)
    assert (b["u"][b["mask"] == 1] > 0).all()
    # Faraday: moles removed over the inventory equal nominal throughput
    n0 = 3.6 * 10 / S.F
    np.testing.assert_allclose(np.trapezoid(-i / 1000 / S.F, t) / n0, b["x"][0, 39], rtol=1e-12)
    assert float(S.charge_transfer_loss(jnp.array(1.0), 1.0)) > 0
    np.testing.assert_allclose(S.charge_transfer_loss(-2.0, 1.0), -S.charge_transfer_loss(2.0, 1.0))


def test_zero_current_limits():
    dt = jnp.full(20, 0.01)
    z = jnp.zeros(20)
    assert float(S.charge_transfer_loss(0.0, 1.0)) == 0
    np.testing.assert_array_equal(S.batch_states(z, jnp.array([0.5, 8.0])), 1.0)
    np.testing.assert_array_equal(S.parallel_states(dt, z, jnp.array([0.1])), 0.0)
    np.testing.assert_array_equal(S.cascade_states(dt, z, 0.1, 4), 0.0)


def test_states_against_reference_solver_and_implicit_convergence():
    tau, h, a = 0.12, 0.05, np.array([1.0, 0.7, 1.3, 0.2])
    got = np.asarray(S.cascade_states(jnp.full(4, h), jnp.asarray(a), tau, 3))
    c = np.zeros(3)
    for i in range(4):
        f = lambda _, y, i=i: (np.r_[a[i], y[:2]] - y) / tau  # noqa: E731
        c = solve_ivp(f, (0, h), c, rtol=1e-11, atol=1e-13).y[:, -1]
        np.testing.assert_allclose(got[i], c, atol=1e-9)
    err = []
    for m in (1, 2, 4, 8):
        e = S.cascade_states(jnp.full(4 * m, h / m), jnp.repeat(jnp.asarray(a), m), tau, 3, True)
        err.append(np.abs(np.asarray(e)[m - 1 :: m] - got).max())
    orders = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert err[-1] < err[0] / 4 and orders[-1] > 0.8
    assert (got >= 0).all() and (got <= a.max()).all()


def test_cascade_balance_and_plug_flow_limit():
    dt, f = jnp.full(400, 0.002), jnp.ones(400)
    c = np.asarray(S.cascade_states(dt, f, 0.05, 4))
    # integral balance: inlet - outlet = accumulation, tau * d(sum C)/dh
    out = np.trapezoid(np.r_[0, c[:, -1]], dx=0.002)
    np.testing.assert_allclose(0.8 - out, 0.05 * c[-1].sum(), atol=2e-5)
    t = np.arange(1, 401) * 0.002
    width = []
    for n in (4, 8, 16):
        y = np.asarray(S.cascade_states(dt, f, 0.36 / n, n))[:, -1]
        width.append(t[np.searchsorted(y, 0.9)] - t[np.searchsorted(y, 0.1)])
    assert width[0] > width[1] > width[2]  # breakthrough sharpens towards plug flow


@pytest.mark.parametrize("name", list(S.BOUNDS))
def test_positive_bounded_parameters(name):
    lo, hi = S.BOUNDS[name]
    v = np.asarray(S.bounded(jnp.array([-50.0, 0.0, 50.0]), name))
    assert (v >= lo * (1 - 1e-12)).all() and (v <= hi * (1 + 1e-12)).all()
    mid = np.sqrt(lo * hi) * 1.1
    np.testing.assert_allclose(S.bounded(S.unbounded(mid, name), name), mid, rtol=1e-10)


@pytest.mark.parametrize("spec", ALL)
def test_voltage_models_are_causal_and_reset(spec):
    b, tr = _batch()
    th = V.init(spec, 1)
    one = lambda z, i: {k: jnp.asarray(z[k][i]) for k in V.FIELDS}  # noqa: E731
    a, la = V.features(spec, th, one(b, 0))
    mod = {k: v.copy() for k, v in tr.items()}
    mod["A", 20][25:, 1] *= 3  # change future current, times and every voltage
    mod["A", 20][25:, 0] += 500
    mod["A", 20][:, 2] = 1.0
    c = D.make_batch(mod, CELLS)
    e, le = V.features(spec, th, one(c, 0))
    np.testing.assert_array_equal(a[:25], e[:25])
    np.testing.assert_array_equal(la[:25], le[:25])
    # reset: a trace alone gives the same features as inside a batch
    solo = D.make_batch({("B", 100): tr["B", 100]}, CELLS)
    x = V.features(spec, th, one(solo, 0))[0]
    np.testing.assert_allclose(x[:33], V.features(spec, th, one(b, 1))[0][:33], atol=1e-13)


@pytest.mark.parametrize("net", [("mlp", 4), ("mlp2", 4), ("gru", 4)])
def test_neural_controls_are_causal(net):
    b, tr = _batch()
    m = V.fit_neural(net, b, steps=50)
    mod = {k: v.copy() for k, v in tr.items()}
    mod["A", 20][25:, 1] *= 3
    mod["A", 20][:, 2] = 1.0
    p, r = V.predict(m, b), V.predict(m, D.make_batch(mod, CELLS))
    np.testing.assert_allclose(p[0, :25], r[0, :25], atol=1e-13)


def test_gradient_matches_finite_differences():
    b, _ = _batch()
    tr, v, w = V._split(b)
    th = V.init(FULL, 1)
    f = lambda p: V._fit_eval(FULL, p, tr, v, w, 1e-3)[0]  # noqa: E731
    g = jax.grad(f)(th)
    for k in th:
        d = jnp.ones_like(th[k])
        fd = (f(th | {k: th[k] + 1e-5 * d}) - f(th | {k: th[k] - 1e-5 * d})) / 2e-5
        np.testing.assert_allclose(jnp.sum(g[k]), fd, rtol=1e-4, atol=1e-9)


def test_capacity_windows_never_use_gaps_or_future():
    s = {"q": {c: 1.0 - 0.001 * c for c in range(1, 100) if c != 40}}
    w = D.windows(s, 2)
    assert w and all(not (o - 19 <= 40 <= o or o + 25 == 40) for _, _, o in w)
    q = np.random.default_rng(0).uniform(0.8, 1.2, (3, 20))
    a = np.asarray(Q.design("reactor_fixed", Q.init(), jnp.asarray(q), jnp.ones((3, 1))))
    assert a.shape == (3, 9)
    flat = np.asarray(Q.reactor_states(Q.init(), jnp.full(20, 0.9)))
    np.testing.assert_allclose(flat[:6], 0.9, atol=1e-12)
