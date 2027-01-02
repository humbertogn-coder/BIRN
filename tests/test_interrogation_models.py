import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from birn.interrogation import generators as g
from birn.interrogation import models as m


@pytest.mark.parametrize("hyp", list(g.HYPOTHESES))
def test_textbook_family_reproduces_known_worlds(hyp):
    w = g.sample_world("known", 21, hyp)
    sched = g.schedule_from_levels(np.random.default_rng(0).integers(0, 9, (3, g.SEGMENTS)))
    mult = g.cell_multipliers(21, 3)
    out = g.simulate(w, sched, mult)
    sw = g.HYPOTHESES[hyp]
    q, e = m.textbook_simulate(
        jnp.asarray(m.world_theta(w)),
        jnp.log(mult),
        jnp.asarray(sched),
        sw["plating"],
        sw["crosstalk"],
    )
    np.testing.assert_allclose(q, out["Q"], atol=1e-12)
    np.testing.assert_allclose(e, out["eps"], atol=1e-14)


def test_active_parameters_are_nested():
    a = {k: set(v) for k, v in m.ACTIVE.items()}
    assert a["no_plating"] < a["base"] < a["crosstalk"]
    assert a["no_plating"] < a["crosstalk_no_plating"] < a["crosstalk"]
    assert len(a["crosstalk"]) == len(m.PARAM_NAMES)


@pytest.mark.parametrize("variant,tol", [("free", 1e-12), ("monotone", 5e-5)])
def test_birn_contains_textbook_base(variant, tol):
    w = g.sample_world("known", 21, "base")
    sched = g.schedule_from_levels(np.random.default_rng(1).integers(0, 9, (2, g.SEGMENTS)))
    mult = g.cell_multipliers(21, 2)
    out = g.simulate(w, sched, mult)
    th = m.world_theta(w)
    tree = m.birn_unflatten(jnp.asarray(m.BIRN_PRIOR[variant]["mean"]))
    tree["log_k"] = jnp.array([th[0], th[2] - np.log(g.S_REF), th[5]])
    tree["Ea"] = jnp.array([th[1], th[3], th[6]])
    orders = m.BIRNPhysicsModel.true_orders()
    orders[1, 3] = th[4]
    tree["orders"] = jnp.asarray(m._raw_orders(orders, variant))
    tree["log_gamma"] = jnp.asarray(th[7])
    q, _ = m.birn_simulate(ravel_pytree(tree)[0], jnp.log(mult), jnp.asarray(sched), variant)
    np.testing.assert_allclose(q, out["Q"], atol=tol)


def test_birn_monotone_orders_are_non_negative_in_reactants():
    raw = jnp.asarray(np.random.default_rng(2).normal(0, 3, (3, 4)))
    o = np.asarray(m.birn_orders(raw, "monotone"))
    assert np.all(o[:, 1:3] >= 0) and np.all(np.abs(o) < 3)
    f = np.asarray(m.birn_orders(raw, "free"))
    np.testing.assert_allclose(o[:, [0, 3]], f[:, [0, 3]])


def test_birn_prior_is_zero_at_mean():
    for v in m.BIRN_VARIANTS:
        r = m.birn_prior_residuals(jnp.asarray(m.BIRN_PRIOR[v]["mean"]), v)
        assert float(jnp.max(jnp.abs(r))) == 0.0
