"""Frozen physarum-v1 screening: train, then evaluate on the test episodes (resumable).

python benchmarks/physarum/run.py --worker K --workers 2
"""

from __future__ import annotations

import argparse
import json
import pickle
import time

import common as C
import jax
import jax.numpy as jnp
import numpy as np

from birn.physarum import network as N
from birn.physarum import tasks as T
from birn.provenance import run_metadata

CFG = json.loads((C.ROOT / "configs/physarum/physarum_v1.json").read_text())


def two_phase(model, params, u, cut, action):
    """Run ``u[:cut]``, intervene on the state, run ``u[cut:]``. No future information used."""

    def one(a):
        (s, _) = N.rollout(model, params, a[:cut])
        s0 = model.state0(params["core"])
        s = dict(s)
        if action in ("reset_nodes", "reset_both"):
            s["x"] = s0["x"]
        if action in ("reset_edges", "reset_both") and "D" in s:
            s["D"] = s0["D"]
        return N.rollout(model, params, a[cut:], s)[1][1]

    return jax.jit(jax.vmap(one))(u)


def frozen_edges(model):
    """The same model with adaptation switched off at inference (edges stay at D(0))."""

    def step(p, s, u):
        out, f = model.step(p, s, u)
        return out | {"D": s["D"]}, f

    return model._replace(step=step)


def evaluate(task, name, params):
    model, out = C.make(name, task), {}
    rng = np.random.default_rng([CFG["test_seed"], C.TASKS.index(task)])
    run = jax.jit(lambda m_u: N.apply_model(model, params, m_u))
    if task == "assoc":
        for d in CFG["test_delays"]:
            u, y = C.batch(task, rng, CFG["n_test"], delay=d, pool=C.TEST_KEYS)
            q = np.asarray(run(u))[:, -4:]
            out[f"pred_{d}"], out[f"y_{d}"] = q, y
            if d in CFG["reset_delays"]:
                for act in ("reset_nodes", "reset_edges", "reset_both"):
                    out[f"{act}_{d}"] = np.asarray(two_phase(model, params, u, 4 + d, act))
        if model.info["edge_states"] and name not in ("fwp",):
            u, y = C.batch(task, rng, CFG["n_test"], delay=5, pool=C.TEST_KEYS)
            q = jax.jit(lambda a: N.apply_model(frozen_edges(model), params, a))(u)
            out["frozen_pred"], out["frozen_y"] = np.asarray(q)[:, -4:], y
    else:
        u, y, since, reg = T.switching(rng, CFG["n_test"])
        out |= {"pred": np.asarray(run(u)), "y": y, "since": since, "regime": reg}
        if model.info["edge_states"] and name not in ("fwp",):
            q = jax.jit(lambda a: N.apply_model(frozen_edges(model), params, a))(u)
            out["frozen_pred"] = np.asarray(q)
    u = jnp.asarray(u[:256])
    run(u)
    t0 = time.perf_counter()
    for _ in range(5):
        jax.block_until_ready(run(u))
    out["infer_us_per_step"] = (time.perf_counter() - t0) / 5 / u.shape[0] / u.shape[1] * 1e6
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = C.ART / "final"
    out.mkdir(exist_ok=True)
    jobs = [(t, m, s) for s in CFG["seeds"] for t in C.TASKS for m in CFG["lr"][t]]
    (out / f"manifest_w{a.worker}.json").write_text(json.dumps(run_metadata(C.ROOT), indent=1))
    for task, name, seed in jobs[a.worker :: a.workers]:
        path = out / f"{task}__{name}__s{seed}.npz"
        if path.exists():
            continue
        c0 = time.process_time()
        params, info = C.train(task, name, seed=seed, lr=CFG["lr"][task][name], steps=C.STEPS)
        res = evaluate(task, name, params)
        meta = {k: info[k] for k in ("val", "compile_s", "train_s", "finite", "history")}
        meta |= C.make(name, task).info | {"params": N.count_params(params["core"])}
        meta["cpu_s"] = time.process_time() - c0
        np.savez_compressed(path, meta=json.dumps(meta), **res)
        path.with_suffix(".pkl").write_bytes(
            pickle.dumps(jax.tree_util.tree_map(np.asarray, params))
        )
        print(f"{path.stem:38s} val {info['val']:.4f} cpu {meta['cpu_s']:.0f}s", flush=True)
    print("DONE", a.worker)


if __name__ == "__main__":
    main()
