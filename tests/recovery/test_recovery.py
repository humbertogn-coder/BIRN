"""Damage bookkeeping and repair rules: no leakage, exact identity when disabled, bounds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn.physarum import network as N
from birn.physarum import transport as X
from birn.recovery import damage as DM
from birn.recovery import mechanisms as ME
from birn.recovery.training import lstm, masked_outputs
from birn.topology import complete

RNG = np.random.default_rng(0)
E6 = complete(6)
MODELS = {
    "physarum": N.physarum(5, 6, E6),
    "gru": N.gru(5, 6),
    "lstm": lstm(5, 6),
    "hebbian": N.hebbian(5, 6),
    "fwp": N.fwp(5, 3, 4),
}


def _setup(fam):
    m = MODELS[fam]
    p = {
        "core": m.init(jax.random.PRNGKey(0)),
        "head": N.head_init(jax.random.PRNGKey(1), m.info["features"], 5),
    }
    s = m.state0(p["core"])
    for _ in range(4):
        s, _ = m.step(p["core"], s, jnp.asarray(RNG.normal(size=5)))
    return m, p, s


@pytest.mark.parametrize("fam", list(MODELS))
def test_removed_units_cannot_influence_the_future(fam):
    m, p, s = _setup(fam)
    unit = np.ones(DM.n_units(fam, s))
    unit[[1, -1]] = 0
    mask = DM.state_mask(fam, jnp.asarray(unit), E6, s)
    junk = {k: jnp.where(mask[k] == 0, 1e3, v) for k, v in s.items()}
    step = DM.masked_step(m.step)
    a, b = s, junk
    for _ in range(5):
        u = jnp.asarray(RNG.normal(size=5))
        a, fa = step(p["core"], a, u, mask)
        b, fb = step(p["core"], b, u, mask)
        np.testing.assert_array_equal(fa, fb)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        assert np.all(np.asarray(a[k])[np.asarray(mask[k]) == 0] == 0)


@pytest.mark.parametrize("fam", list(MODELS))
def test_no_damage_is_the_original_model(fam):
    m, p, s = _setup(fam)
    one = DM.state_mask(fam, jnp.ones(DM.n_units(fam, s)), E6, s)
    u = jnp.asarray(RNG.normal(size=5))
    a, fa = m.step(p["core"], s, u)
    b, fb = DM.masked_step(m.step)(p["core"], s, u, one)
    np.testing.assert_array_equal(fa, fb)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    us = jnp.asarray(RNG.normal(size=(7, 5)))
    ms = {k: jnp.ones((7, *v.shape)) for k, v in s.items()}
    ref = N.rollout(m, p, us)[1][1]
    for reset in (False, True):
        np.testing.assert_allclose(masked_outputs(m, p, us, ms, reset), ref, atol=1e-13)


def test_rules_are_identity_when_disabled_and_bounded():
    _, _, s = _setup("physarum")
    b = jnp.asarray(X.incidence(E6, 6))
    d, x = s["D"], s["x"]
    ref = ME.capacity(jnp.abs(b), d)
    np.testing.assert_array_equal(ME.homeostatic_rule(jnp.abs(b), ref, 0.0)(d, d, x), d)
    np.testing.assert_array_equal(ME.budget_rule(b, 5.0, 0.0, 1.0)(d, d, x), d)
    alive = jnp.asarray(np.r_[np.zeros(1), np.ones(5)])
    m = alive[E6[:, 0]] * alive[E6[:, 1]]
    h = ME.homeostatic_rule(jnp.abs(b), ref, 0.5)
    y = d * m
    for _ in range(500):
        y = h(y, y, x)
    cap = np.asarray(ME.capacity(jnp.abs(b), y))[1:]
    assert np.all(cap <= 1.5 * np.asarray(ref).max())
    assert cap.sum() > float(ME.capacity(jnp.abs(b), d * m)[1:].sum())
    r = ME.budget_rule(b, None, 0.3, 1.0)(d * m, d * m, x)
    np.testing.assert_allclose(r.sum(), (d * m).sum())
    assert np.all(np.asarray(r)[np.asarray(m) == 0] == 0)


@pytest.mark.parametrize("d_init", ["small", "static", "local"])
@pytest.mark.parametrize("x_init", ["zero", "random", "neighbor", "weighted", "equilibrium"])
def test_replacement_uses_no_deleted_state(d_init, x_init):
    _, p, s = _setup("physarum")
    unit = jnp.asarray([0.0, 1, 1, 0, 1, 1])
    m = DM.state_mask("physarum", unit, E6)
    junk = {k: jnp.where(m[k] == 0, 1e3, v) for k, v in s.items()}
    kw = {"x_init": x_init, "d_init": d_init, "key": jax.random.PRNGKey(3)}
    a, b = (ME.replace_units(p["core"], q, unit, E6, **kw) for q in (s, junk))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        keep = np.asarray(m[k]) == 1
        np.testing.assert_array_equal(np.asarray(a[k])[keep], np.asarray(s[k])[keep])


def test_regeneration_disabled_is_the_masked_original():
    m, p, s = _setup("physarum")
    b = jnp.asarray(X.incidence(E6, 6))
    unit = jnp.asarray([1.0, 1, 0, 1, 1, 1])
    mask = DM.state_mask("physarum", unit, E6)
    u = jnp.asarray(RNG.normal(size=5))
    a, _ = DM.masked_step(m.step)(p["core"], s, u, mask)
    pool, ref = jnp.zeros(15, bool), jnp.ones(6)
    c, _ = ME.regeneration_step(
        b, p["core"], DM.apply_mask(s, mask), u, pool=pool, unit=unit, c_ref=ref, theta=1.0
    )
    np.testing.assert_allclose(a["D"], c["D"], atol=1e-14)
    np.testing.assert_allclose(a["x"], c["x"], atol=1e-14)


def test_masks():
    m = DM.unit_masks(np.random.default_rng(0), 10, 2, 20)
    assert m.shape == (20, 10)
    assert len({tuple(r) for r in m}) == 20
    assert np.all(m.sum(1) == 8)
    assert len(DM.unit_masks(np.random.default_rng(0), 10, 1, 20)) == 10
    r = DM.lesion_report("physarum", m[0], complete(10))
    np.testing.assert_allclose([r["units"], r["states"], r["connections"]], [0.2, 19 / 55, 17 / 45])
