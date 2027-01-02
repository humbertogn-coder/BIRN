"""Validation of every voltage candidate (no test data). ``--worker K --workers 2``."""

import argparse
import json
import pickle
import time

import common as C
import jax
import numpy as np

from birn.electrochem import voltage as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    tr, va = C.batches("train", "valid")
    out = C.ART / "validation"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, "linear", s, 1e-5, 0) for n, s in C.PILOT.items()]
    for n, s in C.TUNED.items():
        seeds = C.CFG["seeds"] if V.init(s) else [0]
        jobs += [(n, "linear", s, lam, q) for lam in C.CFG["lambda_grid"] for q in seeds]
    nn = C.CFG["neural"]
    jobs += [
        (n, "net", s, wd, q) for n, s in C.NEURAL.items() for wd in nn["wd"] for q in C.CFG["seeds"]
    ]
    for name, kind, s, reg, seed in jobs[a.worker :: a.workers]:
        path = out / f"{name}__{reg:g}__s{seed}.pkl"
        if path.exists():
            continue
        t0 = time.process_time()
        if kind == "linear":
            m = V.fit(s, tr, va, lam=reg, seed=seed, steps=C.CFG["steps"])
        else:
            m = V.fit_neural(s, tr, va, wd=reg, seed=seed, steps=nn["steps"])
        cpu = time.process_time() - t0
        r = V.metrics(V.predict(m, va), va)
        tm = V.metrics(V.predict(m, tr), tr)["macro"]
        lin, non = V.count(m)
        row = {
            "name": name,
            "reg": reg,
            "seed": seed,
            "cpu_s": cpu,
            "linear": lin,
            "nonlinear": non,
        }
        row |= {"valid": r["macro"].tolist(), "train": tm.tolist()}
        row |= {"cells": {c: v.tolist() for c, v in r["cell"].items()}}
        keep = {k: v for k, v in m.items() if k != "spec"}
        keep = jax.tree_util.tree_map(np.asarray, keep) if kind == "linear" else keep
        path.write_bytes(pickle.dumps((row, s, keep)))
        print(
            f"{path.stem:34s} valid {r['macro'][0]:.3f} train {tm[0]:.3f} cpu {cpu:.1f}", flush=True
        )


def table():
    rows = [pickle.loads(p.read_bytes())[0] for p in sorted((C.ART / "validation").glob("*.pkl"))]
    best = {}
    for n in dict.fromkeys(r["name"] for r in rows):
        by = {}
        for r in rows:
            if r["name"] == n:
                by.setdefault(r["reg"], []).append(r)
        reg = min(by, key=lambda k: np.mean([r["valid"][0] for r in by[k]]))
        v = np.array([r["valid"] for r in by[reg]])
        best[n] = {
            "reg": reg, "valid_MAE": v[:, 0].mean(), "sd": v[:, 0].std(), "RMSE": v[:, 1].mean(),
            "final10": v[:, 2].mean(), "train_MAE": np.mean([r["train"][0] for r in by[reg]]),
            "linear": by[reg][0]["linear"], "nonlinear": by[reg][0]["nonlinear"],
            "cpu_s": np.mean([r["cpu_s"] for r in by[reg]]), "seeds": len(v),
            "cells": {c: np.mean([r["cells"][c][0] for r in by[reg]]) for c in by[reg][0]["cells"]},
        }  # fmt: skip
    return dict(sorted(best.items(), key=lambda q: q[1]["valid_MAE"]))


if __name__ == "__main__":
    main()
    t = table()
    (C.ART / "validation_table.json").write_text(json.dumps(t, indent=1, default=float))
