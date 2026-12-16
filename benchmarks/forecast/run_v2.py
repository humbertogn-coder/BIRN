"""forecast-v2 runner: train models (independent of the test cells), then forecast every split.

Training and prediction are separate so that models can be trained while the fresh test cells
are still being simulated; ``predict`` refuses to run until every test cell exists.

python benchmarks/forecast/run_v2.py configs/forecast/forecast_v2.json train --worker K --workers 2
python benchmarks/forecast/run_v2.py configs/forecast/forecast_v2.json predict
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if "--single-thread" in sys.argv:
    os.environ.setdefault(
        "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = _load("forecast_run_v2base", "run.py")
B, D, F = run.B, run.D, run.F

TRAIN_SPLITS = ("train", "val")
EVAL_SPLITS = ("val", "test_id", "test_ood", "test2_id", "test2_ood")
SMALL = 37


def jobs(cfg):
    """(model, seed, n_train) for every frozen training run (protocol section 4)."""
    out = []
    for m, n_seeds in cfg["runs"]["full"].items():
        out += [(m, s, None) for s in range(n_seeds)]
    for m, n_seeds in cfg["runs"]["small"].items():
        out += [(m, s, SMALL) for s in range(n_seeds)]
    return out


def model_path(cfg, m, seed, n):
    name = f"{m}__s{seed}" + (f"__n{n}" if n else "")
    return run.out_root(cfg) / "models" / f"{name}.pkl"


def fit(m, conf, seed, data):
    t0 = time.time()
    if m == "curve":
        obj = {}
    elif m in run.FLEET:
        _spec, params, hist = run.fit_fleet_model(m, conf, seed, data)
        obj = {"params": jax.tree_util.tree_map(np.asarray, params[0]), "history": hist}
    elif m == "gbt":
        tr = data.batches["train"]
        x, y, *_ = B.gbt_rows(tr, tr["enc_raw"], None)
        obj = {
            "model": B.gbt_fit(
                x,
                y,
                learning_rate=conf["learning_rate"],
                max_leaf_nodes=conf["max_leaf_nodes"],
                l2=conf["l2"],
                seed=seed,
            )
        }
    elif m == "gru":
        tr, va = data.batches["train"], data.batches["val"]
        model, best = B.gru_train(
            B.gru_inputs(tr, tr["enc"]),
            tr,
            B.gru_inputs(va, va["enc"]),
            va,
            hidden=conf["hidden"],
            lr=conf["lr"],
            wd=conf["wd"],
            seed=seed,
        )
        buf = io.BytesIO()
        eqx.tree_serialise_leaves(buf, model)  # equinox modules hold functions: no pickle
        obj = {"model_bytes": buf.getvalue(), "n_static": tr["enc"].shape[1], "val_best": best}
    else:
        raise ValueError(m)
    obj.update({"config": conf, "seed": seed, "seconds": time.time() - t0})
    return obj


def forecast(m, obj, data, split):
    b = data.batches[split]
    conf = obj["config"]
    if m == "curve":
        return B.curve_forecast(b)
    if m in run.FLEET:
        physics, corr = run.FLEET[m]
        spec = F.Spec(
            physics=physics,
            correction=corr,
            latents=conf["latents"],
            seed=obj["seed"],
            clip=bool(conf.get("clip", False)),
        )
        g = jax.tree_util.tree_map(jax.numpy.asarray, obj["params"])
        q, r, _ = F.forecast(spec, (g, None), run._fleet_batch(b), sig_eps=conf["sig_eps"])
        return q, r
    if m == "gbt":
        xs, _, cell, kind, pos = B.gbt_rows(b, b["enc_raw"], None)
        return B.gbt_assemble(b, obj["model"].predict(xs), cell, kind, pos)
    if m == "gru":
        template = B.GRUSeq2Seq(obj["n_static"], conf["hidden"], jax.random.PRNGKey(0))
        model = eqx.tree_deserialise_leaves(io.BytesIO(obj["model_bytes"]), template)
        return B.gru_predict(model, B.gru_inputs(b, b["enc"]), b)
    raise ValueError(m)


def cmd_train(cfg, worker, workers):
    sel = run.load_cfg(run.selection_path(cfg))["selected"]
    todo = [j for i, j in enumerate(jobs(cfg)) if i % workers == worker]
    datas, t0 = {}, time.time()
    for k, (m, seed, n) in enumerate(todo):
        path = model_path(cfg, m, seed, n)
        if path.exists():
            continue
        if n not in datas:
            datas[n] = run.Data(cfg, splits=TRAIN_SPLITS, n_train=n)
        try:
            obj = fit(m, sel[m], seed, datas[n])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump(obj, f)
            tmp.replace(path)
            print(
                f"  {k + 1}/{len(todo)} {path.stem} ({obj['seconds']:.0f}s) "
                f"total {time.time() - t0:.0f}s",
                flush=True,
            )
        except Exception as exc:  # record failures
            print(f"  {k + 1}/{len(todo)} {path.stem} FAILED {exc!r}", flush=True)
    print(f"worker {worker} finished in {time.time() - t0:.0f} s", flush=True)


def cmd_predict(cfg):
    for s in ("test2_id", "test2_ood"):
        n_files = len(list((run.out_root(cfg) / "cells" / s).glob("*.npz")))
        if n_files < cfg["splits"][s]["n"]:
            raise SystemExit(f"{s}: {n_files} of {cfg['splits'][s]['n']} cells simulated")
    datas = {}
    out_dir = run.out_root(cfg) / "final"
    for m, seed, n in jobs(cfg):
        path = model_path(cfg, m, seed, n)
        if not path.exists():
            print("missing model", path.stem)
            continue
        if n not in datas:
            datas[n] = run.Data(cfg, splits=tuple(cfg["splits"]), n_train=n)
        with open(path, "rb") as f:
            obj = pickle.load(f)
        preds = {s: forecast(m, obj, datas[n], s) for s in EVAL_SPLITS}
        info = {"seconds": obj["seconds"], "n_train": n or len(datas[n].batches["train"]["seeds"])}
        run.save(out_dir / f"{path.stem}.npz", preds, info, obj["config"], datas[n])
        print("  predicted", path.stem, flush=True)
    dropped = {s: datas[None].dropped[s] for s in datas[None].dropped}
    (run.out_root(cfg) / "attrition.json").write_text(json.dumps(dropped, indent=1) + "\n")
    print("attrition", dropped)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("command", choices=["train", "predict"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single-thread", action="store_true")
    a = ap.parse_args(argv)
    cfg = run.load_cfg(a.config)
    run.CFG = cfg
    if a.command == "train":
        cmd_train(cfg, a.worker, a.workers)
    else:
        cmd_predict(cfg)


if __name__ == "__main__":
    main()
