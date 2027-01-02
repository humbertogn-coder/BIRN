"""Train the missing checkpoints: topologies (R3), LSTM, and damage-aware models (F).

python benchmarks/recovery/train.py NAME VARIANT   (VARIANT: standard | node | edge | reset)
"""

import json
import pickle
import sys
import time

import core as K
import jax
import numpy as np

from birn.recovery.training import fit_damaged, lstm

CFG = json.loads((K.ROOT / "configs/recovery/self_repair_v1.json").read_text())


def data(name, variant, seed, model, units):
    """Same association stream as physarum-v1, plus damage in half of the episodes: 10-30 %
    of the units fail 0..delay steps before the first query."""
    C = K.C
    rng, vrng = (np.random.default_rng([seed, 0, i]) for i in (1, 2))
    drng = np.random.default_rng([seed, 0, 3])
    fam = K.FAMILY.get(name, "physarum")
    edges = None if fam != "physarum" else K.TOPO[name][1]
    s0 = model.state0(model.init(jax.random.PRNGKey(0)))
    shapes = {k: np.zeros(v.shape, np.float32) for k, v in s0.items()}

    def masks(size, delay):
        out = {k: np.ones((size, 28, *v.shape), np.float32) for k, v in shapes.items()}
        if variant == "standard":
            return out
        for e in np.flatnonzero(drng.random(size) < 0.5):
            t = 24 - int(drng.integers(0, delay + 1))
            span = slice(t, t + 1) if variant == "reset" else slice(t, None)
            if variant == "edge":
                kill = drng.random(shapes["D"].shape) < drng.uniform(0.1, 0.5)
                out["D"][e, span] *= 1 - kill
                continue
            unit = np.ones(units, np.float32)
            k = max(1, round(units * drng.uniform(0.1, 0.3)))
            unit[drng.choice(units, k, replace=False)] = 0
            for q, v in _mask(fam, unit, edges, shapes).items():
                out[q][e, span] *= v
        return out

    def make(r, size):
        delay = int(r.integers(0, 21))
        u, y = K.T.association(r, C.TRAIN_KEYS, size, delay=delay, pad=20 - delay)
        return u, y, masks(size, delay)

    stream = [make(rng, C.BATCH) for _ in range(C.N_STREAM)]
    parts = [make(vrng, 64) for _ in range(8)]
    val = (*(np.concatenate([q[i] for q in parts]) for i in (0, 1)),
           {k: np.concatenate([q[2][k] for q in parts]) for k in shapes})  # fmt: skip
    return stream, val


def _mask(fam, unit, edges, shapes):
    if fam == "physarum":
        return {"x": unit, "D": unit[edges[:, 0]] * unit[edges[:, 1]]}
    if fam == "hebbian":
        return {"x": unit, "D": np.outer(unit, unit)}
    if fam == "fwp":
        m = shapes["D"].shape[0]
        return {"x": unit[:m], "D": np.outer(unit[:m], unit[m:])}
    return {k: unit for k in shapes}


if __name__ == "__main__":
    name, variant = sys.argv[1:3]
    for seed in CFG["seeds"] if len(sys.argv) < 4 else map(int, sys.argv[3].split(",")):
        p = K.path(name, seed, variant)
        if p.exists():
            continue
        if name in K.FAMILY:
            model = lstm(K.N_IN, 6) if name == "lstm" else K.C.MODELS[name](K.N_IN)
        else:
            model = K.N.physarum(K.N_IN, *K.TOPO[name])
        s0 = model.state0(model.init(jax.random.PRNGKey(0)))
        units = K.DM.n_units(K.FAMILY.get(name, "physarum"), s0)
        stream, val = data(name, variant, seed, model, units)
        t0 = time.process_time()
        params, v = fit_damaged(
            model, lambda i, st=stream: st[i % len(st)], val, seed=seed, lr=CFG["train_lr"][name],
            steps=CFG["train_steps"], n_in=K.N_IN, reset=variant == "reset",
        )  # fmt: skip
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps(jax.tree_util.tree_map(np.asarray, params)))
        cpu = time.process_time() - t0
        n = K.N.count_params(params["core"])
        log = K.ART / "models/training_log.jsonl"
        with log.open("a") as fh:
            row = {
                "name": name,
                "variant": variant,
                "seed": seed,
                "val": v,
                "cpu_s": cpu,
                "params": n,
            }
            fh.write(json.dumps(row) + "\n")
        print(f"{p.stem} val {v:.3f} cpu {cpu:.0f}s params {n}", flush=True)
