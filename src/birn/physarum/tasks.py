"""Generators for the in-context tasks. None of them uses transport or Physarum dynamics.

Every episode draws a new relation, so a model with frozen parameters can only succeed by
storing the relation in its dynamic state.
"""

from __future__ import annotations

import numpy as np

__all__ = ["association", "key_pools", "rls_predict", "switching"]


def key_pools(d: int = 8, n_test: int = 64, seed: int = 0):
    """Disjoint train / test pools of +-1 keys (split of all ``2**d`` patterns)."""
    allk = 2.0 * ((np.arange(2**d)[:, None] >> np.arange(d)) & 1) - 1.0
    perm = np.random.default_rng(seed).permutation(len(allk))
    return allk[perm[n_test:]], allk[perm[:n_test]]


def association(rng, pool, batch, n_pairs=4, delay=10, pad=0):
    """Store ``n_pairs`` key -> +-1 associations, wait, then query each key once.

    Input channels: key (d), value, write flag, query flag. ``pad`` blank steps precede the
    episode. Returns inputs (B, T, d+3), targets (B, n_pairs); the queries are the last
    ``n_pairs`` steps, in random order.
    """
    d = pool.shape[1]
    t = pad + 2 * n_pairs + delay
    u = np.zeros((batch, t, d + 3), np.float32)
    idx = np.argsort(rng.random((batch, len(pool))), axis=1)[:, :n_pairs]
    keys = pool[idx]
    vals = rng.choice([-1.0, 1.0], (batch, n_pairs))
    order = np.argsort(rng.random((batch, n_pairs)), axis=1)
    rows = np.arange(batch)[:, None]
    u[:, pad : pad + n_pairs, :d] = keys
    u[:, pad : pad + n_pairs, d] = vals
    u[:, pad : pad + n_pairs, d + 1] = 1.0
    u[:, -n_pairs:, :d] = keys[rows, order]
    u[:, -n_pairs:, d + 2] = 1.0
    return u, vals[rows, order].astype(np.float32)


def switching(rng, batch, length=60, d=3, min_gap=15, noise=0.05):
    """Online linear regression whose hidden weights jump at random times.

    ``y_t = w_r . a_t + noise``; the input at ``t`` is ``(a_t, a_{t-1}, y_{t-1})``, so every
    model observes the evidence of a switch one step after it. Two switches per sequence.
    Returns inputs (B, T, 2d+1), targets (B, T) and steps since the last switch (B, T).
    """
    a = rng.normal(size=(batch, length, d))
    s1 = rng.integers(min_gap, length - 2 * min_gap + 1, batch)
    s2 = np.array([rng.integers(k + min_gap, length - min_gap + 1) for k in s1])
    w = rng.normal(size=(batch, 3, d))
    w /= np.linalg.norm(w, axis=2, keepdims=True)
    t = np.arange(length)[None]
    reg = (t >= s1[:, None]).astype(int) + (t >= s2[:, None])
    since = t - np.where(reg == 0, 0, np.where(reg == 1, s1[:, None], s2[:, None]))
    y = np.einsum("btd,btd->bt", a, w[np.arange(batch)[:, None], reg])
    y = y + noise * rng.normal(size=y.shape)
    u = np.zeros((batch, length, 2 * d + 1))
    u[..., :d] = a
    u[:, 1:, d : 2 * d] = a[:, :-1]
    u[:, 1:, 2 * d] = y[:, :-1]
    return u.astype(np.float32), y.astype(np.float32), since, reg


def rls_predict(u, d=3, forget=0.85, delta=1.0):
    """Recursive least squares with forgetting: the classical solution of ``switching``."""
    batch, length, _ = u.shape
    w = np.zeros((batch, d))
    p = np.tile(np.eye(d) / delta, (batch, 1, 1))
    out = np.zeros((batch, length))
    for t in range(length):
        if t > 0:
            a, y = u[:, t, d : 2 * d], u[:, t, 2 * d]
            pa = np.einsum("bij,bj->bi", p, a)
            k = pa / (forget + np.einsum("bi,bi->b", a, pa))[:, None]
            w = w + k * (y - np.einsum("bi,bi->b", w, a))[:, None]
            p = (p - np.einsum("bi,bj->bij", k, pa)) / forget
        out[:, t] = np.einsum("bi,bi->b", w, u[:, t, :d])
    return out
