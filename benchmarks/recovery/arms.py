"""Interventions compared in self-repair-v1. Each arm = (init at damage time, rule per step)."""

from __future__ import annotations

import core as K
import jax
import jax.numpy as jnp
import numpy as np

from birn.recovery import mechanisms as ME


def calibration(net, n=1024, delay=20):
    """Training-key statistics of the intact network at the damage time (static references)."""
    u, _ = K.episodes("val", n, delay=delay, seed=900)
    s = K.encode(net, u)
    aux = {f"mean_{k}": v.mean(0) for k, v in s.items()}
    if net.family == "physarum":
        aux |= {
            "b": net.b,
            "c_ref": jnp.abs(net.b).T @ aux["mean_D"],
            "edges": jnp.asarray(net.edges),
        }
        aux |= {"budget": aux["mean_D"].sum(), "key": jax.random.PRNGKey(7)}
    aux |= {f"sd_{k}": v.std(0) for k, v in s.items()}
    aux["s0"], aux["rkey"] = net.s0, jax.random.PRNGKey(11)
    return aux


# ---- rules -----------------------------------------------------------------------------
def r1(aux):
    return ME.homeostatic_rule(jnp.abs(aux["b"]), aux["c_ref"], aux["gamma"])


def r2_fixed(aux):
    return ME.budget_rule(aux["b"], aux["budget"], aux["rho"], aux["p"])


def r2_adaptive(aux):
    return ME.budget_rule(aux["b"], None, aux["rho"], aux["p"])


# ---- interventions at the damage time ----------------------------------------------------
def uniform(core, s, unit, aux):
    m = unit[aux["edges"][:, 0]] * unit[aux["edges"][:, 1]]
    return s | {"D": ME.uniform_rescale(s["D"] * m, aux["budget"])}, unit


def _replace(x_init, d_init):
    def f(core, s, unit, aux):
        new = ME.replace_units(
            core, s, unit, aux["edges"], x_init=x_init, d_init=d_init, key=aux["key"],
            x_mean=aux["mean_x"], d_mean=aux["mean_D"],
        )  # fmt: skip
        return new, jnp.ones_like(unit)

    f.__name__ = f"replace_{x_init}_{d_init}"
    return f


REPLACE = {
    (x, d): _replace(x, d)
    for x in ("zero", "random", "neighbor", "weighted", "equilibrium")
    for d in ("small", "static", "local")
}
mean_replacement = _replace("mean", "mean")
R5 = REPLACE["equilibrium", "local"]
R5_STATIC = REPLACE["equilibrium", "static"]
NODE_KEYS, EDGE_KEYS = ("w_in", "b_in", "lam"), ("d0", "beta", "dmax", "k")


def _new_static(kind):
    """R5 when the static parameters of the compartment are lost as well.

    ``random``: drawn again (a random surviving-independent draw with the trained scale of
    each parameter group). ``average``: a spare whose parameters are the average of the
    surviving nodes and edges. The head is not part of a compartment and keeps its weights.
    """

    def f(core, s, unit, aux):
        e = aux["edges"]
        ea = unit[e[:, 0]] * unit[e[:, 1]]
        new = dict(core)
        ks = jax.random.split(
            jax.random.fold_in(
                aux["key"], jnp.sum(unit * 2.0 ** jnp.arange(unit.size)).astype(int)
            ),
            7,
        )
        for q, k in zip(ks, NODE_KEYS + EDGE_KEYS, strict=True):
            m = unit if k in NODE_KEYS else ea
            v = core[k]
            m = m.reshape((-1,) + (1,) * (v.ndim - 1))
            mu = (m * v).sum(0) / m.sum(0)
            fill = mu * jnp.ones_like(v)
            if kind == "random":
                sd = jnp.sqrt((m * (v - mu) ** 2).sum(0) / m.sum(0))
                fill = mu + sd * jax.random.normal(q, v.shape)
            new[k] = m * v + (1 - m) * fill
        st, alive = R5(new, s, unit, aux)
        return st, alive, new

    return f


R5_RANDOM_STATIC, R5_SPARE = _new_static("random"), _new_static("average")


def _generic(which, masker):
    """Any family: lost states restart from static initial values or the training mean."""

    def f(core, s, unit, aux):
        m = masker(unit)
        ref = aux["s0"] if which == "static" else {k: aux[f"mean_{k}"] for k in s}
        if which == "random":
            ks = jax.random.split(aux["rkey"], len(s))
            ref = {
                k: aux[f"sd_{k}"] * jax.random.normal(q, s[k].shape)
                for q, k in zip(ks, s, strict=True)
            }
            if "edges" in aux:  # conductances must stay positive
                ref["D"] = jnp.abs(ref["D"])
        return {k: v * m[k] + (1 - m[k]) * ref[k] for k, v in s.items()}, jnp.ones_like(unit)

    return f


_GENERIC = {}


def generic(which, net):
    return _GENERIC.setdefault((which, net.name), _generic(which, net.mask))


def summarize(pred, y):
    """(times, masks, episodes, 4) -> accuracy per time (percent) and MSE."""
    a, e = K.scores(pred, y)
    return 100 * a.mean((1, 2)), e.mean((1, 2))


def masks(net, k, count, seed):
    return K.DM.unit_masks(np.random.default_rng([seed, k]), net.units, k, count)
