"""+25-cycle capacity forecast from a 20-cycle window. Time constants are in cycles."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

__all__ = [
    "KINDS",
    "design",
    "fit_gru",
    "fit_linear",
    "gru_predict",
    "linear_predict",
    "reactor_states",
]

KINDS = ("ridge_lags", "reactor_fixed", "reactor_learned", "matched_poly")
TAU, TAU_S, K = (1.0, 4.0, 12.0), 4.0, 0.02
LO, HI = np.log(0.3), np.log(60.0)


def _raw(v):
    s = (np.log(v) - LO) / (HI - LO)
    return np.log(s / (1 - s))


def init(seed=0):
    raw = np.array([*map(_raw, TAU), _raw(TAU_S), 0.0])
    if seed:
        raw = raw + np.random.default_rng(seed).normal(size=5)
    return jnp.asarray(raw)


def reactor_states(theta, q):
    """Three parallel tanks, three in series (all start at the first value) and a batch
    inventory ``db/dn = -k q b`` from one; exact step of one cycle. ``theta`` (5,), q (H,)."""
    tau = jnp.exp(LO + (HI - LO) * jax.nn.sigmoid(theta[:4]))
    k = K * jnp.exp(theta[4])
    gain = -jnp.expm1(-1.0 / tau)

    def f(s, v):
        p = s[:3] + gain[:3] * (v - s[:3])
        inlet, out = v, []
        for j in range(3):  # each stage sees the updated outlet of the previous one
            inlet = s[3 + j] + gain[3] * (inlet - s[3 + j])
            out.append(inlet)
        return jnp.concatenate([p, jnp.stack(out)]), None

    s = jax.lax.scan(f, jnp.full(6, q[0]), q[1:])[0]
    return jnp.concatenate([s, jnp.exp(-k * jnp.sum(q))[None]])


def design(kind, theta, q, meta):
    """Features for windows ``q`` (N, H), already divided by the window scale."""
    last = q[:, -1:]
    if kind == "ridge_lags":
        z = q
    elif kind == "matched_poly":  # seven Legendre projections: same count as reactor states
        n = np.linspace(-1, 1, q.shape[1])
        z = q @ np.polynomial.legendre.legvander(n, 6) / q.shape[1]
        z = jnp.concatenate([z, last], 1)
    else:
        z = jnp.concatenate([jax.vmap(lambda v: reactor_states(theta, v))(q), last], 1)
    return jnp.concatenate([z, meta], 1)


def _solve(a, y, w, lam):
    mu = w @ a / w.sum()
    sd = jnp.sqrt(w @ (a - mu) ** 2 / w.sum()) + 1e-6
    ym = w @ y / w.sum()
    s = (a - mu) / sd
    c = jnp.linalg.solve(
        (s * w[:, None]).T @ s + lam * w.sum() * jnp.eye(a.shape[1]), (s * w[:, None]).T @ (y - ym)
    )
    return mu, sd, ym, c


def _out(head, a):
    mu, sd, ym, c = head
    return (a - mu) / sd @ c + ym


@partial(jax.jit, static_argnums=0)
def _obj(kind, theta, q, meta, y, w, lam):
    a = design(kind, theta, q, meta)
    head = _solve(a, y, w, lam)
    val = w @ (_out(head, a) - y) ** 2 / w.sum() + lam * jnp.sum(head[3] ** 2)
    return val + 1e-6 * jnp.sum((theta - init()) ** 2)


def fit_linear(kind, q, meta, y, w, lam, seed=0, steps=200):
    """``y``: normalized change over the horizon. Learned rates use variable projection."""
    q, meta, y, w = map(jnp.asarray, (q, meta, y, w))
    th = init(seed if kind == "reactor_learned" else 0)
    if kind == "reactor_learned":
        tx = optax.adam(0.05)
        st = tx.init(th)
        g = jax.jit(jax.grad(partial(_obj, kind)))
        for _ in range(steps):
            up, st = tx.update(g(th, q, meta, y, w, lam), st)
            th = optax.apply_updates(th, up)
    return {"kind": kind, "theta": th, "head": _solve(design(kind, th, q, meta), y, w, lam)}


def linear_predict(m, q, meta):
    a = design(m["kind"], m["theta"], jnp.asarray(q), jnp.asarray(meta))
    return np.asarray(_out(m["head"], a))


def _gru(p, q, meta, h):
    def cell(s, v):
        i = jnp.concatenate([v[None], s])
        a = p["w"][: 2 * h] @ i + p["b"][: 2 * h]
        keep, r = jax.nn.sigmoid(a[:h]), jax.nn.sigmoid(a[h:])
        c = jnp.tanh(p["w"][2 * h :] @ jnp.concatenate([v[None], r * s]) + p["b"][2 * h :])
        return keep * s + (1 - keep) * c, None

    s = jax.lax.scan(cell, jnp.zeros(h), (q - 1.0) * 5)[0]
    return p["o"] @ jnp.concatenate([s, meta]) + p["c"]


def fit_gru(q, meta, y, w, seed=0, h=4, steps=400, wd=1e-2):
    q, meta, y, w = map(jnp.asarray, (q, meta, y, w))
    k = jax.random.split(jax.random.PRNGKey(seed), 2)
    p = {
        "w": jax.random.normal(k[0], (3 * h, 1 + h)) / np.sqrt(1 + h),
        "b": jnp.concatenate([jnp.ones(h), jnp.zeros(2 * h)]),
        "o": 0.1 * jax.random.normal(k[1], (h + meta.shape[1],)),
        "c": w @ y / w.sum(),
    }
    tx = optax.adamw(optax.cosine_decay_schedule(1e-2, steps, 0.05), weight_decay=wd)
    st = tx.init(p)

    @jax.jit
    def step(p, st):
        def loss(z):
            r = jax.vmap(lambda a, b: _gru(z, a, b, h))(q, meta) - y
            return w @ r**2 / w.sum()

        up, st = tx.update(jax.grad(loss)(p), st, p)
        return optax.apply_updates(p, up), st

    for _ in range(steps):
        p, st = step(p, st)
    return {"p": p, "h": h}


def gru_predict(m, q, meta):
    return np.asarray(
        jax.vmap(lambda a, b: _gru(m["p"], a, b, m["h"]))(jnp.asarray(q), jnp.asarray(meta))
    )
