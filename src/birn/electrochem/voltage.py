"""Terminal-voltage models: features with a closed-form linear head, and neural controls."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from birn.electrochem import states as S

__all__ = ["Spec", "count", "features", "fit", "fit_neural", "metrics", "predict", "solve_head"]

FIELDS = ("t", "dt", "u", "feed", "x", "meta")
PILOT = {"k": (0.5, 2.0, 8.0), "tau": (0.015, 0.08, 0.35), "tau_s": 0.12, "u0": 1.0, "rho": 0.02}


@dataclass(frozen=True)
class Spec:
    """One competing model.

    ``head``: ``basic`` (time, current, protocol, age), ``e0`` (effective voltage surface) or
    ``spline`` (nonreactor: cubic in throughput). ``reactors``: any of B, C, S, P4, P8, P16.
    ``learn``: bounded reactor rates are trained. ``kinetics``: ``none`` | ``fixed`` |
    ``learned`` polarisation. ``inventory``: transferable charge per nominal charge depends on
    protocol, age and design (9 parameters); reactor clocks scale with it. ``depletion``: a
    logarithmic term in the remaining inventory. ``knots``: truncated cubics of throughput
    (nonreactor control), on the same scaled clock as the reactors. ``cross``: spline terms or
    reactor states interact with protocol and age.
    ``implicit``: backward-Euler S as in the pilot.
    """

    head: str = "basic"
    reactors: tuple = ()
    learn: bool = False
    kinetics: str = "none"
    inventory: bool = False
    depletion: bool = False
    knots: int = 0
    cross: bool = False
    implicit: bool = False


def _drivers(meta):
    """1, age, charge rate, groups, age x group: the nine inventory drivers."""
    return jnp.concatenate([meta, meta[1] * meta[3:6]])


def init(spec, seed=0):
    """Seed 0 starts at the pilot constants; other seeds draw rates log-uniformly."""
    rng = np.random.default_rng(seed)
    th = {}

    def draw(name, pilot):
        raw = np.asarray(S.unbounded(pilot, name))
        return jnp.asarray(raw if seed == 0 else rng.uniform(-2, 2, raw.shape))

    if spec.learn:
        if "B" in spec.reactors:
            th["k"] = draw("k", PILOT["k"])
        if "C" in spec.reactors:
            th["tau"] = draw("tau", PILOT["tau"])
        if "S" in spec.reactors:
            th["tau_s"] = draw("tau", PILOT["tau_s"])
        if any(r.startswith("P") for r in spec.reactors):
            th["tau_p"] = draw("tau_total", 3 * PILOT["tau_s"])
    if spec.kinetics == "learned":
        th["u0"], th["rho"] = draw("u0", 1.0), draw("rho", 0.02)
    if spec.inventory:
        th["w"] = jnp.asarray(rng.normal(size=9) * (0.02 if seed else 0.0))
    return th


def features(spec, th, tr):
    """Design matrix (T, F) and polarisation loss (T,) for one trace. Causal in every input."""
    t, dt, u, feed, x, meta = (tr[k] for k in FIELDS)
    q = jnp.exp(_drivers(meta) @ th["w"]) if spec.inventory else 1.0
    xs, dts = x / q, dt / q
    m = jnp.broadcast_to(meta, (len(t), meta.size))
    a = meta[1]
    if spec.head == "e0":
        z = 1 - xs
        hinge = [jnp.maximum(0.25 - z, 0) ** 2, jnp.maximum(0.12 - z, 0) ** 2]
        cols = [m, jnp.stack([z, z * z, z**3, *hinge, a * xs, a * xs * xs], 1)]
    elif spec.head == "spline":
        cols = [m, jnp.stack([t, u, x, x * x, x**3], 1)]
    else:
        cols = [m, jnp.stack([t, u], 1)]
    if spec.depletion:
        eps = 0.02  # smooth positive floor: the nominal inventory can be exceeded
        cols.append(jnp.log(eps * jax.nn.softplus((1 - xs) / eps))[:, None])
    get = lambda k, name, pilot: S.bounded(th[k], name) if k in th else jnp.asarray(pilot)  # noqa: E731
    for r in spec.reactors:
        if r == "B":
            cols.append(S.batch_states(xs, get("k", "k", PILOT["k"])))
        elif r == "C":
            cols.append(S.parallel_states(dts, feed, get("tau", "tau", PILOT["tau"])))
        elif r == "S":
            tau = get("tau_s", "tau", PILOT["tau_s"])
            cols.append(S.cascade_states(dts, feed, tau, 3, spec.implicit))
        else:  # plug flow: taps at 1/4, 1/2 and the outlet, so every N has three readouts
            n = int(r[1:])
            c = S.cascade_states(dts, feed, get("tau_p", "tau_total", 0.36) / n, n)
            cols.append(c[:, jnp.array([n // 4 - 1, n // 2 - 1, n - 1])])
    if spec.knots:
        kn = jnp.linspace(0.05, 0.95, spec.knots)
        cols.append(jnp.maximum(xs[:, None] - kn, 0) ** 3 * 10)  # same clock as the reactors
    if spec.cross:
        poly = [jnp.ones_like(x), u, *([x, x * x, x**3] if spec.head == "spline" else [])]
        base = jnp.concatenate([jnp.stack(poly, 1), *cols[2:]], 1)
        d = _drivers(meta)
        out = (base[:, None, :] * d[None, :, None]).reshape(len(t), -1)
    else:
        out = jnp.concatenate(cols, 1)
    loss = jnp.zeros_like(t)
    if spec.kinetics != "none":
        u0 = S.bounded(th["u0"], "u0") if "u0" in th else PILOT["u0"]
        rho = S.bounded(th["rho"], "rho") if "rho" in th else PILOT["rho"]
        loss = S.charge_transfer_loss(u, u0) + rho * u
    return out, loss


def solve_head(a, y, w, lam):
    """Ridge with equal total weight per trace; the intercept (column 0) is not penalised."""
    f = a.shape[-1]
    aw = a * w[..., None]
    pen = lam * jnp.eye(f).at[0, 0].set(0.0)
    return jnp.linalg.solve(jnp.einsum("btf,btg->fg", aw, a) + pen, jnp.einsum("btf,bt->f", aw, y))


def _split(batch):
    return (
        {k: jnp.asarray(batch[k]) for k in FIELDS},
        jnp.asarray(batch["v"]),
        jnp.asarray(batch["w"]),
    )


@partial(jax.jit, static_argnums=0)
def _fit_eval(spec, th, tr, v, w, lam):
    a, loss = jax.vmap(lambda z: features(spec, th, z))(tr)
    c = solve_head(a, v + loss, w, lam)
    r = jnp.einsum("btf,f->bt", a, c) - loss - v
    reg = 1e-3 * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(th))
    return jnp.sum(w * r**2) + lam * jnp.sum(c[1:] ** 2) + 1e-3 * reg, c


@partial(jax.jit, static_argnums=0)
def _apply(spec, th, c, tr):
    a, loss = jax.vmap(lambda z: features(spec, th, z))(tr)
    return jnp.einsum("btf,f->bt", a, c) - loss


@partial(jax.jit, static_argnums=0)
def _step(spec, th, st, tr, v, w, lam):
    g = jax.grad(lambda p: _fit_eval(spec, p, tr, v, w, lam)[0])(th)
    up, st = _TX.update(g, st)
    return optax.apply_updates(th, up), st


_TX = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.03))


def fit(spec, train, valid=None, *, lam=1e-5, seed=0, steps=400, every=20):
    """Head in closed form inside the loss (variable projection); rates by Adam.

    With ``valid`` the checkpoint with the lowest validation MAE is kept.
    """
    tr, v, w = _split(train)
    th = init(spec, seed)
    best = {"spec": spec, "theta": th, "coef": np.asarray(_fit_eval(spec, th, tr, v, w, lam)[1])}
    if not th:
        return best
    st, score = _TX.init(th), np.inf
    if valid is not None:
        score = metrics(predict(best, valid), valid)["macro"][0]
    for i in range(steps):
        th, st = _step(spec, th, st, tr, v, w, lam)
        if (i + 1) % every == 0 or i == steps - 1:
            m = {
                "spec": spec,
                "theta": th,
                "coef": np.asarray(_fit_eval(spec, th, tr, v, w, lam)[1]),
            }
            s = np.inf if valid is None else metrics(predict(m, valid), valid)["macro"][0]
            if valid is None or s < score:
                best, score = m, s
    return best


def predict(model, batch):
    if "net" in model:
        return np.asarray(
            _net_apply(model["net"], model["params"], _net_input(batch, model["scale"]))
        )
    return np.asarray(
        _apply(model["spec"], model["theta"], jnp.asarray(model["coef"]), _split(batch)[0])
    )


def count(model):
    if "net" in model:
        return 0, int(sum(np.size(p) for p in jax.tree_util.tree_leaves(model["params"])))
    return len(model["coef"]), int(
        sum(np.size(p) for p in jax.tree_util.tree_leaves(model["theta"]))
    )


def metrics(pred, batch):
    """MAE / RMSE / final-10 %-of-time MAE in mV: samples -> trace -> cell -> macro."""
    e, m = 1000 * (pred - batch["v"]), batch["mask"]
    n = m.sum(1)
    late = m * (batch["t"] >= 0.9 * batch["t"].max(1, keepdims=True))
    tr = np.stack(
        [
            (abs(e) * m).sum(1) / n,
            np.sqrt((e**2 * m).sum(1) / n),
            (abs(e) * late).sum(1) / late.sum(1),
        ],
        1,
    )
    cells = list(dict.fromkeys(c for c, _ in batch["keys"]))
    per = {c: tr[[i for i, k in enumerate(batch["keys"]) if k[0] == c]].mean(0) for c in cells}
    return {"trace": tr, "cell": per, "macro": np.mean(list(per.values()), 0)}


# ---- neural controls with the same causal inputs ------------------------------------------
def _raw_input(batch):
    n = batch["t"].shape[1]
    m = np.repeat(batch["meta"][:, None, 1:], n, 1)
    return np.concatenate([m, np.stack([batch[k] for k in ("t", "x", "u")], -1)], -1)


def _net_input(batch, scale):
    return jnp.asarray((_raw_input(batch) - scale[0]) / scale[1])


def _net_init(net, key, n_in):
    kind, h = net
    k = jax.random.split(key, 4)
    g = lambda q, a, b: jax.random.normal(q, (a, b)) / np.sqrt(b)  # noqa: E731
    if kind == "mlp":
        return {"w1": g(k[0], h, n_in), "b1": jnp.zeros(h), "w2": g(k[1], 1, h), "b2": jnp.zeros(1)}
    if kind == "mlp2":
        p = _net_init(("mlp", h), key, n_in)
        return p | {"wm": g(k[2], h, h), "bm": jnp.zeros(h)}
    return {
        "w": jnp.concatenate([g(k[0], 3 * h, n_in), g(k[1], 3 * h, h)], 1),
        "b": jnp.concatenate([jnp.ones(h), jnp.zeros(2 * h)]),
        "w2": g(k[2], 1, h), "b2": jnp.zeros(1),
    }  # fmt: skip


@partial(jax.jit, static_argnums=0)
def _net_apply(net, p, inp):
    """Outputs volts: 3.8 + 0.3 * network."""
    kind, h = net
    if kind.startswith("mlp"):
        y = jnp.tanh(inp @ p["w1"].T + p["b1"])
        if kind == "mlp2":
            y = jnp.tanh(y @ p["wm"].T + p["bm"])
    else:

        def cell(s, v):
            a = p["w"][: 2 * h] @ jnp.concatenate([v, s]) + p["b"][: 2 * h]
            keep, r = jax.nn.sigmoid(a[:h]), jax.nn.sigmoid(a[h:])
            c = jnp.tanh(p["w"][2 * h :] @ jnp.concatenate([v, r * s]) + p["b"][2 * h :])
            s = keep * s + (1 - keep) * c
            return s, s

        y = jax.vmap(lambda q: jax.lax.scan(cell, jnp.zeros(h), q)[1])(inp)
    return 3.8 + 0.3 * (y @ p["w2"].T + p["b2"])[..., 0]


def fit_neural(net, train, valid=None, *, wd=1e-3, seed=0, steps=3000, lr=1e-2, every=50):
    raw, m = _raw_input(train), train["mask"].astype(bool)
    scale = (raw[m].mean(0), np.maximum(raw[m].std(0), 1e-2))
    x, v, w = _net_input(train, scale), jnp.asarray(train["v"]), jnp.asarray(train["w"])
    p = _net_init(net, jax.random.PRNGKey(seed), raw.shape[-1])
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(lr, steps, 0.05), weight_decay=wd),
    )
    st = tx.init(p)

    @jax.jit
    def step(p, st):
        g = jax.grad(lambda q: jnp.sum(w * (_net_apply(net, q, x) - v) ** 2) / len(v) * 100)(p)
        up, st = tx.update(g, st, p)
        return optax.apply_updates(p, up), st

    best, score = None, np.inf
    for i in range(steps):
        p, st = step(p, st)
        if (i + 1) % every == 0:
            mod = {"net": net, "params": p, "scale": scale}
            s = np.inf if valid is None else metrics(predict(mod, valid), valid)["macro"][0]
            if best is None or valid is None or s < score:
                best, score = mod, s
    return best
