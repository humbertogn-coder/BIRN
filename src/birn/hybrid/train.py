"""Vectorised training of many runs of one model on one problem.

A *run* is (seed, data slot, learning rate). Runs share the data pools and differ in the
initial parameters, the training subset (first ``n_train`` of a seed-specific
permutation, so subsets are nested across slots of the same seed), the validation subset
(first ``n_val`` of a seed-specific permutation), the targets (a slot can carry a different
noise level) and the learning rate. All runs of a (model, problem, width) are compiled once
and run with ``jax.vmap``.

Optimiser: Adam on gradients clipped to global norm ``CLIP`` (the same for every model);
mini-batches of ``BATCH`` drawn with replacement from the run's training subset; the
validation loss is evaluated every ``EVAL_EVERY`` steps and the parameters with the lowest
validation loss are kept (early stopping by checkpoint selection).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax

CLIP = 10.0
BATCH = 64
EVAL_EVERY = 100


def _masked_mse(pred, y, n):
    mask = jnp.arange(y.shape[0]) < n
    return jnp.sum(jnp.where(mask, (pred - y) ** 2, 0.0)) / n


@functools.lru_cache(maxsize=64)
def make_runner(init, apply, steps: int):
    n_evals = steps // EVAL_EVERY
    tx = optax.chain(optax.clip_by_global_norm(CLIP), optax.scale_by_adam())

    def one_run(key, lr, slot, perm_tr, perm_va, n_tr, n_va, x_tr, y_tr, x_va, y_va):
        k_init, k_batch = jax.random.split(key)
        params = init(k_init)
        opt_state = tx.init(params)
        ytr = y_tr[slot][perm_tr]
        xtr = x_tr[perm_tr]
        xva, yva = x_va[perm_va], y_va[slot][perm_va]

        def loss_fn(p, xb, yb):
            return jnp.mean((apply(p, xb) - yb) ** 2)

        def val_loss(p):
            return _masked_mse(apply(p, xva), yva, n_va)

        def step(carry, k):
            p, s = carry
            idx = jax.random.randint(k, (BATCH,), 0, n_tr)
            _, g = jax.value_and_grad(loss_fn)(p, xtr[idx], ytr[idx])
            gnorm = optax.global_norm(g)
            upd, s = tx.update(g, s, p)
            p = jax.tree_util.tree_map(lambda a, u: a - lr * u, p, upd)
            return (p, s), gnorm

        def block(carry, keys):
            p, s, best_p, best_v, best_i, i = carry
            (p, s), gnorms = jax.lax.scan(step, (p, s), keys)
            v = val_loss(p)
            v = jnp.where(jnp.isfinite(v), v, jnp.inf)
            better = v < best_v
            best_p = jax.tree_util.tree_map(lambda a, b: jnp.where(better, a, b), p, best_p)
            best_v = jnp.where(better, v, best_v)
            best_i = jnp.where(better, i + 1, best_i)
            return (p, s, best_p, best_v, best_i, i + 1), (v, gnorms)

        keys = jax.random.split(k_batch, n_evals * EVAL_EVERY).reshape(n_evals, EVAL_EVERY, 2)
        v0 = val_loss(params)
        init_carry = (
            params,
            opt_state,
            params,
            jnp.where(jnp.isfinite(v0), v0, jnp.inf),
            jnp.asarray(0),
            jnp.asarray(0),
        )
        (_, _, best_p, best_v, best_i, _), (curve, gnorms) = jax.lax.scan(block, init_carry, keys)
        g = gnorms.reshape(-1)
        finite = jnp.isfinite(g)
        gf = jnp.where(finite, g, jnp.nan)
        stats = {
            "grad_max": jnp.nanmax(gf),
            "grad_median": jnp.nanmedian(gf),
            "grad_nonfinite": 1.0 - jnp.mean(finite),
            "grad_clipped": jnp.mean(jnp.where(finite, g > CLIP, False)),
        }
        return best_p, best_v, best_i * EVAL_EVERY, curve, stats

    runner = jax.jit(jax.vmap(one_run, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None, None, None)))
    evaluate = jax.jit(jax.vmap(apply, in_axes=(0, None)))
    return runner, evaluate


def nmse(pred: np.ndarray, y: np.ndarray, var: float) -> np.ndarray:
    """Per-run normalised MSE, ``pred`` (R, n); non-finite predictions give ``inf``."""
    err = np.mean((pred - y[None]) ** 2, axis=1) / var
    return np.where(np.isfinite(err), err, np.inf)
