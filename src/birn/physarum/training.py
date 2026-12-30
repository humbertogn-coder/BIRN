"""One training loop for every sequence model (Adam, cosine schedule, best validation step)."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.physarum.network import apply_model, head_init

__all__ = ["fit"]


def fit(model, sampler, val, *, seed, lr, steps, n_in, eval_every=100):
    """``sampler(step) -> (u, y)``; the loss is the MSE on the last ``y.shape[1]`` steps.

    Returns the parameters with the lowest validation MSE and a dict with the history and the
    compile and run times (separate).
    """
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    params = {"core": model.init(k1), "head": head_init(k2, model.info["features"], n_in)}
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, steps, 0.05))
    )
    opt = tx.init(params)

    def loss(p, u, y):
        return jnp.mean((apply_model(model, p, u)[:, -y.shape[1] :] - y) ** 2)

    @jax.jit
    def step(p, o, u, y):
        v, g = jax.value_and_grad(loss)(p, u, y)
        up, o = tx.update(g, o)
        return optax.apply_updates(p, up), o, v

    evaluate = jax.jit(loss)
    u, y = sampler(0)
    t0 = time.perf_counter()
    jax.block_until_ready(step(params, opt, u, y))
    float(evaluate(params, *val))
    compile_s = time.perf_counter() - t0
    best, best_v, hist = params, np.inf, []
    t0 = time.perf_counter()
    for i in range(steps):
        params, opt, tr = step(params, opt, *sampler(i))
        if (i + 1) % eval_every == 0 or i == steps - 1:
            v = float(evaluate(params, *val))
            hist.append((i + 1, float(tr), v))
            if np.isfinite(v) and v < best_v:
                best, best_v = params, v
    return best, {
        "history": hist,
        "val": best_v,
        "compile_s": compile_s,
        "train_s": time.perf_counter() - t0,
        "finite": bool(np.isfinite(hist[-1][2])),
    }
