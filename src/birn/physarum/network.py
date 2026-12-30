"""Sequence models with one interface, so that every comparison shares head and training.

A model is ``Model(init, state0, step, info)``:
``init(key) -> params``; ``state0(params) -> state`` (a dict of arrays; ``"x"`` holds the fast
node/hidden state, ``"D"`` the slow edge/trace state if any);
``step(params, state, u) -> (state, features)``. The head is a shared one-hidden-layer MLP.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from birn.physarum.adaptation import conductance_step, reinforcement
from birn.physarum.transport import dynamic_step, edge_flux, incidence

__all__ = [
    "D_MIN",
    "Model",
    "apply_model",
    "count_params",
    "fast_weights",
    "fwp",
    "gru",
    "head_apply",
    "head_init",
    "hebbian",
    "physarum",
    "rollout",
]

D_MIN = 1e-3  # keeps the graph connected; far below trained conductances


class Model(NamedTuple):
    init: Any
    state0: Any
    step: Any
    info: dict


def _sp(x):
    return jax.nn.softplus(x)


def _isp(y):
    return jnp.log(jnp.expm1(y))


def _dense(key, n_out, n_in, scale=1.0):
    return scale * jax.random.normal(key, (n_out, n_in)) / np.sqrt(n_in)


def physarum(
    n_in,
    n,
    edges,
    *,
    adapt=True,
    law="hill",
    readout="x",
    train_internal=True,
    couple=True,
    single_rate=False,
):
    """Adaptive transport network (P2), and its controls.

    ``adapt=False``: P0, conductances trained but fixed in time.
    ``law``: ``hill`` | ``saturating`` | ``linear`` | ``hebb`` (sign-sensitive ``x_i x_j``
    correlation in place of the flux magnitude, same bounds).
    ``readout``: ``x`` | ``D`` | ``xD``.
    ``train_internal=False``: P1 reservoir, every internal parameter stays at its random value.
    ``couple=False``: edge states evolve identically but transport uses the initial
    conductances: E ordinary leaky states (the equal-state control).
    ``single_rate``: one shared decay rate for all edges.
    """
    b = jnp.asarray(incidence(edges, n), jnp.zeros(()).dtype)
    ne = len(edges)

    def init(key):
        k = jax.random.split(key, 7)
        rate = jnp.exp(jax.random.uniform(k[4], (ne,), minval=np.log(0.01), maxval=np.log(0.3)))
        if single_rate:
            rate = jnp.array([0.05])
        p = {
            "w_in": _dense(k[0], n, n_in, 2.0),
            "b_in": 0.1 * jax.random.normal(k[1], (n,)),
            "lam": _isp(jnp.exp(jax.random.uniform(k[2], (n,), minval=-1.5, maxval=0.7))),
            "d0": _isp(0.1 + 0.2 * jax.random.uniform(k[3], (ne,))),
        }
        if adapt or not couple:
            p |= {
                "beta": _isp(rate),
                "dmax": _isp(1.0 + jax.random.uniform(k[5], (ne,))),
                "k": _isp(0.1 + 0.4 * jax.random.uniform(k[6], (ne,))),
            }
        return p

    def state0(p):
        s = {"x": jnp.zeros(n)}
        if adapt or not couple:
            s["D"] = D_MIN + _sp(p["d0"])
        return s

    def step(p, s, u):
        p = p if train_internal else jax.lax.stop_gradient(p)
        d0 = D_MIN + _sp(p["d0"])
        d = s["D"] if (adapt and couple) else d0
        x = dynamic_step(b, d, _sp(p["lam"]), s["x"], p["w_in"] @ u + p["b_in"])
        out = {"x": x}
        if "D" in s:
            if law == "hebb":
                r = _pair_product(b, x) / _sp(p["k"]) ** 2
                f = 0.5 * (1.0 + r / (1.0 + jnp.abs(r)))
            else:
                f = reinforcement(law, edge_flux(b, d, x), _sp(p["k"]))
            beta = _sp(p["beta"])
            out["D"] = conductance_step(s["D"], f, beta * _sp(p["dmax"]), beta, D_MIN)
        feats = [out["x"]] if readout in ("x", "xD") else []
        if readout in ("D", "xD"):
            feats.append(out["D"])
        return out, jnp.concatenate(feats)

    n_feat = {"x": n, "D": ne, "xD": n + ne}[readout]
    dyn = ne if (adapt or not couple) else 0
    return Model(init, state0, step, {"features": n_feat, "node_states": n, "edge_states": dyn})


def _pair_product(b, x):
    """``x_i x_j`` on every edge from the incidence matrix."""
    s, d = jnp.abs(b) @ x, b @ x
    return 0.25 * (s**2 - d**2)


def gru(n_in, h):
    def init(key):
        k = jax.random.split(key, 3)
        return {
            "w": jnp.concatenate([_dense(k[0], 3 * h, n_in), _dense(k[1], 3 * h, h)], axis=1),
            "b": jnp.concatenate([jnp.ones(h), jnp.zeros(2 * h)]),
        }

    def step(p, s, u):
        x = s["x"]
        w, bias = p["w"], p["b"]
        zr = jax.nn.sigmoid(w[: 2 * h] @ jnp.concatenate([u, x]) + bias[: 2 * h])
        keep, r = zr[:h], zr[h:]
        c = jnp.tanh(w[2 * h :] @ jnp.concatenate([u, r * x]) + bias[2 * h :])
        x = keep * x + (1 - keep) * c
        return {"x": x}, x

    info = {"features": h, "node_states": h, "edge_states": 0}
    return Model(init, lambda p: {"x": jnp.zeros(h)}, step, info)


def hebbian(n_in, h):
    """Differentiable plasticity (after Miconi et al. 2018): slow weights plus a Hebbian trace
    with trained per-connection gains.

    The plastic term acts on the current pre-activation (one inner iteration, as in
    ``fast_weights``) and the trace pairs units of the same step. Without this a query could
    only be answered one step late, while transport answers within the step.
    """

    def init(key):
        k = jax.random.split(key, 3)
        return {
            "u": _dense(k[0], h, n_in),
            "w": _dense(k[1], h, h, 0.5),
            "a": _dense(k[2], h, h, 0.5),
            "b": jnp.zeros(h),
            "eta": jnp.array(-2.0),
        }

    def step(p, s, u):
        x, tr = s["x"], s["D"]
        pre = p["u"] @ u + p["w"] @ x + p["b"]
        new = jnp.tanh(pre + (p["a"] * tr) @ jnp.tanh(pre))
        eta = jax.nn.sigmoid(p["eta"])
        return {"x": new, "D": (1 - eta) * tr + eta * jnp.outer(new, new)}, new

    info = {"features": h, "node_states": h, "edge_states": h * h}
    return Model(init, lambda p: {"x": jnp.zeros(h), "D": jnp.zeros((h, h))}, step, info)


def fast_weights(n_in, h):
    """Fast-weight RNN (Ba et al. 2016): one inner iteration, layer normalisation.

    A bias inside the normalisation and a 1e-2 variance floor keep gradients finite on blank
    inputs, where the variance across units would otherwise vanish.
    """

    def init(key):
        k = jax.random.split(key, 2)
        return {
            "u": _dense(k[0], h, n_in),
            "w": 0.5 * jnp.eye(h) + _dense(k[1], h, h, 0.1),
            "gain": jnp.ones(h),
            "b": jnp.zeros(h),
            "c": 0.5 * jax.random.normal(jax.random.split(key, 3)[2], (h,)),
            "decay": jnp.array(3.0),
            "eta": _isp(jnp.array(0.5)),
        }

    def step(p, s, u):
        x, a = (
            s["x"],
            jax.nn.sigmoid(p["decay"]) * s["D"] + _sp(p["eta"]) * jnp.outer(s["x"], s["x"]),
        )
        pre = p["w"] @ x + p["u"] @ u + p["c"]
        z = pre + a @ jnp.tanh(pre)
        z = (z - z.mean()) / jnp.sqrt(z.var() + 1e-2)
        new = jnp.tanh(p["gain"] * z + p["b"])
        return {"x": new, "D": a}, new

    info = {"features": h, "node_states": h, "edge_states": h * h}
    return Model(init, lambda p: {"x": jnp.zeros(h), "D": jnp.zeros((h, h))}, step, info)


def fwp(n_in, m, d):
    """Fast-weight programmer (linear attention with decay): ``M <- c M + gate v k^T``, read M q."""

    def init(key):
        k = jax.random.split(key, 4)
        return {
            "k": _dense(k[0], d, n_in),
            "q": _dense(k[1], d, n_in),
            "v": _dense(k[2], m, n_in),
            "gate": _dense(k[3], 1, n_in),
            "decay": jnp.array(3.0),
        }

    def step(p, s, u):
        out = s["D"] @ jnp.tanh(p["q"] @ u)
        gate = jax.nn.sigmoid(p["gate"] @ u)[0]
        w = jnp.outer(p["v"] @ u, jnp.tanh(p["k"] @ u))
        return {"x": out, "D": jax.nn.sigmoid(p["decay"]) * s["D"] + gate * w}, out

    info = {"features": m, "node_states": 0, "edge_states": m * d}
    return Model(init, lambda p: {"x": jnp.zeros(m), "D": jnp.zeros((m, d))}, step, info)


def head_init(key, n_feat, n_in, width=16):
    """Shared head on (features, current input)."""
    k1, k2 = jax.random.split(key)
    return {
        "w1": _dense(k1, width, n_feat + n_in),
        "b1": jnp.zeros(width),
        "w2": _dense(k2, 1, width),
        "b2": jnp.zeros(1),
    }


def head_apply(p, f, u):
    h = jnp.tanh(p["w1"] @ jnp.concatenate([f, u]) + p["b1"])
    return (p["w2"] @ h + p["b2"])[0]


def rollout(model, params, u, state=None):
    """States, outputs of one sequence ``u`` (T, n_in); starts from ``state0`` by default."""
    s0 = model.state0(params["core"]) if state is None else state

    def f(s, ut):
        s, feat = model.step(params["core"], s, ut)
        return s, (s, head_apply(params["head"], feat, ut))

    return jax.lax.scan(f, s0, u)


def apply_model(model, params, u):
    """Outputs for a batch of sequences (B, T, n_in) -> (B, T)."""
    return jax.vmap(lambda a: rollout(model, params, a)[1][1])(u)


def count_params(tree) -> int:
    return int(sum(np.size(v) for v in jax.tree_util.tree_leaves(tree)))
