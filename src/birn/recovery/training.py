"""Training with damage injected inside the episode, and an LSTM control."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.physarum.network import Model, _dense, head_apply, head_init

__all__ = ["fit_damaged", "lstm", "masked_outputs"]


def lstm(n_in, h):
    def init(key):
        k = jax.random.split(key, 2)
        return {
            "w": jnp.concatenate([_dense(k[0], 4 * h, n_in), _dense(k[1], 4 * h, h)], axis=1),
            "b": jnp.concatenate([jnp.ones(h), jnp.zeros(3 * h)]),
        }

    def step(p, s, u):
        z = p["w"] @ jnp.concatenate([u, s["x"]]) + p["b"]
        f, i, o, g = jnp.split(z, 4)
        c = jax.nn.sigmoid(f) * s["c"] + jax.nn.sigmoid(i) * jnp.tanh(g)
        x = jax.nn.sigmoid(o) * jnp.tanh(c)
        return {"x": x, "c": c}, x

    info = {"features": h, "node_states": 2 * h, "edge_states": 0}
    return Model(init, lambda p: {"x": jnp.zeros(h), "c": jnp.zeros(h)}, step, info)


def masked_outputs(model, params, u, m_seq, reset):
    """Outputs of one episode. ``m_seq``: dict of (T, ...) masks applied before each step.

    ``reset=False``: masked states stay removed. ``reset=True``: ``m_seq`` is zero only at the
    damage step and the lost states restart from their static initial values.
    """
    s0 = model.state0(params["core"])

    def f(s, inp):
        ut, m = inp
        s = {k: v * m[k] + (reset * (1 - m[k]) * s0[k]) for k, v in s.items()}
        s, feat = model.step(params["core"], s, ut)
        if not reset:
            s = {k: v * m[k] for k, v in s.items()}
            feat = feat * m["x"]
        return s, head_apply(params["head"], feat, ut)

    return jax.lax.scan(f, s0, (u, m_seq))[1]


def fit_damaged(model, sampler, val, *, seed, lr, steps, n_in, reset, eval_every=100):
    """As ``birn.physarum.training.fit`` with ``sampler(i) -> (u, y, mask sequences)``."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    params = {"core": model.init(k1), "head": head_init(k2, model.info["features"], n_in)}
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, steps, 0.05))
    )
    opt = tx.init(params)

    def loss(p, u, y, m):
        q = jax.vmap(lambda a, b: masked_outputs(model, p, a, b, reset))(u, m)
        return jnp.mean((q[:, -y.shape[1] :] - y) ** 2)

    @jax.jit
    def step(p, o, *data):
        g = jax.grad(loss)(p, *data)
        up, o = tx.update(g, o)
        return optax.apply_updates(p, up), o

    evaluate = jax.jit(loss)
    best, best_v = params, np.inf
    for i in range(steps):
        params, opt = step(params, opt, *sampler(i))
        if (i + 1) % eval_every == 0:
            v = float(evaluate(params, *val))
            if np.isfinite(v) and v < best_v:
                best, best_v = params, v
    return best, best_v
