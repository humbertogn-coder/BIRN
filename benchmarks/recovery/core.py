"""Shared pieces of self-repair-v1: checkpoints, pre-query states, damaged evaluation."""

from __future__ import annotations

import pickle
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/physarum"))

import common as C  # noqa: E402  (sets single-thread XLA flags before importing jax)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from birn.physarum import network as N  # noqa: E402
from birn.physarum import tasks as T  # noqa: E402
from birn.physarum import transport as X  # noqa: E402
from birn.recovery import damage as DM  # noqa: E402
from birn.recovery.training import lstm  # noqa: E402
from birn.topology import complete, ring  # noqa: E402

ART = ROOT / "artifacts/recovery/self-repair-v1"
SEEDS = (0, 1, 2)
N_IN = 11


def modular(n=16, modules=4, bridges=2):
    """``modules`` cliques joined in a ring by ``bridges`` edges between neighbours."""
    s = n // modules
    e = {(m * s + i, m * s + j) for m in range(modules) for i in range(s) for j in range(i + 1, s)}
    for m in range(modules):
        q = (m + 1) % modules
        e |= {tuple(sorted((m * s + r, q * s + (r + 2) % s))) for r in range(bridges)}
    return np.array(sorted(e), dtype=np.int32)


TOPO = {
    "P2_x": (10, complete(10)),
    "P2_linear_lr03": (10, complete(10)),
    "P2_small_world": (18, X.small_world(18, 4, 0.2, 0)),
    "ring": (28, ring(28)),
    "random": (14, X.sparse_random(14, 41, 0)),
    "modular": (17, None),
}
TOPO["modular"] = (16, modular())
FAMILY = {
    "gru_params": "gru",
    "gru_states": "gru",
    "hebbian": "hebbian",
    "fwp": "fwp",
    "lstm": "lstm",
}


class Net:
    """A frozen checkpoint with its family, edges and masked step."""

    def __init__(self, name, seed, variant=""):
        self.name, self.seed = name, seed
        self.family = FAMILY.get(name, "physarum")
        if self.family == "physarum":
            self.n, self.edges = TOPO[name]
            law = "linear" if name.startswith("P2_linear") else "hill"
            self.model = N.physarum(N_IN, self.n, self.edges, law=law)
            self.b = jnp.asarray(X.incidence(self.edges, self.n), jnp.float32)
        else:
            self.edges = None
            self.model = lstm(N_IN, 6) if name == "lstm" else C.MODELS[name](N_IN)
        self.params = jax.tree_util.tree_map(
            jnp.asarray, pickle.loads(path(name, seed, variant).read_bytes())
        )
        self.core, self.head = self.params["core"], self.params["head"]
        self.s0 = self.model.state0(self.core)
        self.units = DM.n_units(self.family, self.s0)
        self.step = DM.masked_step(self.model.step)

    def mask(self, unit):
        return DM.state_mask(self.family, unit, self.edges, self.s0)

    def report(self, unit):
        return DM.lesion_report(self.family, unit, self.edges, self.s0)


def path(name, seed, variant=""):
    if variant:
        return ART / f"models/{name}__{variant}__s{seed}.pkl"
    old = ROOT / "artifacts/physarum/physarum-v1"
    if name == "P2_linear_lr03":
        return old / f"posthoc/assoc__{name}__s{seed}.pkl"
    p = old / f"final/assoc__{name}__s{seed}.pkl"
    return p if p.exists() else ART / f"models/{name}__standard__s{seed}.pkl"


def episodes(split, n, delay=20, seed=0, n_pairs=4):
    """``val`` uses training keys (tuning, calibration); ``test`` uses the disjoint test keys."""
    pool = C.TRAIN_KEYS if split == "val" else C.TEST_KEYS
    rng = np.random.default_rng([{"val": 55001, "test": 88001}[split], seed])
    return T.association(rng, pool, n, n_pairs=n_pairs, delay=delay)


@partial(jax.jit, static_argnums=0)
def _encode(step, core, s0, u):
    def one(a):
        return jax.lax.scan(lambda s, v: (step(core, s, v)[0], None), s0, a)[0]

    return jax.vmap(one)(u)


def encode(net, u):
    """States at the end of the blank delay (before the queries)."""
    return _encode(net.model.step, net.core, net.s0, jnp.asarray(u[:, :-4]))


def _identity(d, d_prev, x):
    return d


@partial(jax.jit, static_argnames=("step", "init", "rule", "times", "make_mask"))
def _run(step, init, rule, times, make_mask, core, head, s, units, uq, aux):
    """Predictions (times, masks, episodes, 4).

    ``init(core, state, unit, aux)`` acts once, at the damage time; ``rule(aux)`` after every
    later step. Each recovery time queries its own copy of the state.
    """

    def advance(core, st, u, m):
        out, feat = step(core, st, u, m)
        if "D" in out and rule is not _identity:
            out = out | {"D": rule(aux)(out["D"], st["D"], out["x"]) * m["D"]}
        return out, feat

    def query(core, st, q, m):
        def f(a, v):
            a, feat = advance(core, a, v, m)
            return a, N.head_apply(head, feat, v)

        return jax.lax.scan(f, st, q)[1]

    def one(unit, st, q):
        st, alive, *new_core = init(core, st, unit, aux)
        c = new_core[0] if new_core else core
        m = make_mask(alive)
        st = DM.apply_mask(st, m)
        outs, t0 = [], 0
        blank = jnp.zeros_like(q[0])
        for t in times:
            if t > t0:
                st = jax.lax.scan(
                    lambda a, _: (advance(c, a, blank, m)[0], None), st, None, length=t - t0
                )[0]
                t0 = t
            outs.append(query(c, st, q, m))
        return jnp.stack(outs)

    return jnp.moveaxis(jax.vmap(jax.vmap(one, (None, 0, 0)), (0, None, None))(units, s, uq), 2, 0)


def removed(core, st, unit, aux):
    """Permanent removal, no replacement."""
    return st, unit


_STEPS, _MASKERS = {}, {}


def evaluate(net, s, units, u, times=(0,), init=removed, rule=_identity, aux=None):
    """Compiled code is shared between seeds of one architecture."""
    step = _STEPS.setdefault(net.name, net.step)
    mk = _MASKERS.setdefault(net.name, net.mask)
    uq = jnp.asarray(u[:, -4:])
    out = _run(
        step, init, rule, tuple(times), mk, net.core, net.head, s, jnp.asarray(units), uq, aux
    )
    return np.asarray(out)


@partial(jax.jit, static_argnames=("step", "init", "rule", "make_mask"))
def _play(step, init, rule, make_mask, core, head, s, units, u, aux):
    def one(unit, st, us):
        st, alive = init(core, st, unit, aux)
        m = make_mask(alive)

        def f(a, v):
            out, feat = step(core, a, v, m)
            if "D" in out and rule is not _identity:
                out = out | {"D": rule(aux)(out["D"], a["D"], out["x"]) * m["D"]}
            return out, N.head_apply(head, feat, v)

        return jax.lax.scan(f, DM.apply_mask(st, m), us)

    return jax.vmap(jax.vmap(one, (None, 0, 0)), (0, None, None))(units, s, u)


def play(net, s, units, u, init=removed, rule=_identity, aux=None):
    """Damage, then an arbitrary input ``u`` (episodes, T, n_in): final states and outputs."""
    step = _STEPS.setdefault(net.name, net.step)
    mk = _MASKERS.setdefault(net.name, net.mask)
    return _play(
        step, init, rule, mk, net.core, net.head, s, jnp.asarray(units), jnp.asarray(u), aux
    )


def scores(pred, y):
    """accuracy and MSE per episode: arrays (..., episodes)."""
    return ((pred > 0) == (y > 0)).mean(-1), ((pred - y) ** 2).mean(-1)
