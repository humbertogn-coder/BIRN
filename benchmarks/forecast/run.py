"""Runner for forecast-v1.

    python benchmarks/forecast/run.py CONFIG tune  --models m1,m2 [--worker K --workers N]
    python benchmarks/forecast/run.py CONFIG select
    python benchmarks/forecast/run.py CONFIG final --models ... [--worker K --workers N]
    python benchmarks/forecast/run.py CONFIG sizes --models ... [--worker K --workers N]

``tune``: every configuration of a model's grid, trained on ``train`` and scored on ``val``
(mean per-cell forecast RMSE). ``select`` freezes the best configuration per model.
``final``: selected configurations, seeds 0-2 for stochastic models, forecasts of ``val``,
``test_id`` and ``test_ood``. ``sizes``: the same on nested subsets of the training cells.
Results: ``artifacts/forecast/<experiment>/<phase>/<model>__<config>__s<seed>[__n<size>].npz``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if "--single-thread" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from birn.forecast import baselines as B  # noqa: E402
from birn.forecast import data as D  # noqa: E402
from birn.forecast import fleet as F  # noqa: E402

FLEET = {  # model -> (physics, correction)
    "phys": (True, "none"),
    "neural": (False, "neural"),
    "ude_mlp": (True, "mlp"),
    "ude_kan": (True, "kan"),
    "ude_sparse": (True, "sparse"),
    "ude_seq": (True, "mlp"),
}
GRIDS = {
    "curve": [{}],
    "phys": [
        {"latents": la, "sig_eps": s} for la in ("map", "amortized") for s in (None, 1e-4, 2e-5)
    ],
    "neural": [
        {"latents": la, "sig_eps": s, "l1": 1e-3}
        for la in ("map", "amortized")
        for s in (None, 1e-4)
    ],
    "ude_mlp": [
        {"latents": la, "sig_eps": s, "l1": r}
        for la in ("map", "amortized")
        for s in (None, 1e-4)
        for r in (1e-4, 1e-2)
    ],
    "ude_kan": [
        {"latents": la, "sig_eps": s, "l1": 1e-3}
        for la in ("map", "amortized")
        for s in (None, 1e-4)
    ],
    "ude_sparse": [
        {"latents": la, "sig_eps": s, "l1": r}
        for la in ("map", "amortized")
        for s in (None, 1e-4)
        for r in (1e-3, 1e-1)
    ],
    "ude_seq": [
        {"latents": "sequence", "sig_eps": s, "l1": r} for s in (None, 1e-4) for r in (1e-4, 1e-2)
    ],
    "gbt": [
        {"learning_rate": a, "max_leaf_nodes": b, "l2": c}
        for a, b, c in itertools.product((0.03, 0.1), (7, 31), (0.0, 1.0))
    ],
    "phys_gbt": [
        {"learning_rate": a, "max_leaf_nodes": b, "l2": c}
        for a, b, c in itertools.product((0.03, 0.1), (7, 31), (0.0, 1.0))
    ],
    "gru": [
        {"hidden": h, "lr": a, "wd": w}
        for h, a, w in itertools.product((16, 32), (1e-3, 3e-3), (1e-4, 1e-2))
    ],
}
# Every model whose training depends on a random seed (amortized encoders, network
# initialisation, the physics fits inside phys_gbt) is run with 3 seeds.
STOCHASTIC = {"phys", "phys_gbt", "neural", "ude_mlp", "ude_kan", "ude_sparse", "ude_seq", "gru"}
HYBRID = ("ude_mlp", "ude_kan", "ude_sparse", "ude_seq", "phys_gbt")
NON_HYBRID = ("curve", "phys", "gbt", "gru", "neural")
FLEET_STEPS = 3000
CROSS_FOLDS = 5


def load_cfg(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_root(cfg):
    return ROOT / "artifacts" / "forecast" / cfg["experiment"]


def selection_path(cfg):
    return ROOT / "configs" / "forecast" / f"{cfg['experiment'].replace('-', '_')}_selection.json"


def config_id(c):
    return "default" if not c else "_".join(f"{k}{v}" for k, v in sorted(c.items()))


class Data:
    def __init__(self, cfg, splits=("train", "val", "test_id", "test_ood"), n_train=None):
        root = out_root(cfg) / "cells"
        self.batches, self.dropped = {}, {}
        for s in splits:
            cells, dropped = D.load_split(root, s)
            self.dropped[s] = dropped
            if not cells:
                continue
            cells = [D.add_noise(c, cfg["noise"], 7 * c["seed"] + 1) for c in cells]
            if s == "train" and n_train is not None:
                order = np.random.default_rng(12345).permutation(len(cells))
                cells = [cells[i] for i in sorted(order[:n_train])]
            self.batches[s] = D.stack(cells)
            self.batches[s]["seeds"] = np.array([c["seed"] for c in cells])
        raw = {s: F.encoder_features(b) for s, b in self.batches.items()}
        mu, sd = raw["train"].mean(0), raw["train"].std(0) + 1e-9
        for s, b in self.batches.items():
            b["enc_raw"] = raw[s]
            b["enc"] = (raw[s] - mu) / sd


def _fleet_batch(b):
    out = {k: b[k] for k in ("events", "q", "eps", "rpt", "enc")}
    out["enc_seq"] = F.early_sequence(b)
    return out


def fit_fleet_model(name, conf, seed, data, train=None):
    physics, corr = FLEET[name]
    spec = F.Spec(
        physics=physics,
        correction=corr,
        latents=conf["latents"],
        seed=seed,
        clip=bool(conf.get("clip", False)),
    )
    tr = train if train is not None else data.batches["train"]
    val = data.batches["val"]
    sig = conf["sig_eps"]

    def val_score(params):
        q, _, _ = F.forecast(spec, params, _fleet_batch(val), sig_eps=sig)
        return D.forecast_errors(q, val["q_true"])["rmse"]

    params, hist = F.fit_fleet(
        spec,
        _fleet_batch(tr),
        steps=FLEET_STEPS,
        lr=1e-2,
        sig_eps=sig,
        l1=conf.get("l1", 0.0),
        val=val_score,
        eval_every=250,
        enc_l2=conf.get("enc_l2", 0.0),
        ema=conf.get("ema", 0.0),
    )
    return spec, params, hist


def run_model(name, conf, seed, data, eval_splits):
    """Train ``name`` with ``conf`` and forecast ``eval_splits``. Returns dict of predictions."""
    t0 = time.time()
    out, info = {}, {}
    if name == "curve":
        for s in eval_splits:
            out[s] = B.curve_forecast(data.batches[s])
    elif name in FLEET:
        spec, params, hist = fit_fleet_model(name, conf, seed, data)
        info["history"] = hist
        for s in eval_splits:
            q, r, _ = F.forecast(
                spec, params, _fleet_batch(data.batches[s]), sig_eps=conf["sig_eps"]
            )
            out[s] = (q, r)
        if name == "ude_sparse":
            g = params[0]
            info["library"] = np.asarray(np.log1p(np.exp(np.asarray(g["lib"])))).tolist()
            info["caplib"] = np.asarray(g["caplib"]).tolist()
        if name == "phys":
            info["globals"] = {k: float(v) for k, v in params[0].items() if np.ndim(v) == 0}
    elif name in ("gbt", "phys_gbt"):
        extra = {}
        if name == "phys_gbt":
            extra = phys_features(data, seed)
        tr = data.batches["train"]
        x, y, *_ = B.gbt_rows(tr, tr["enc_raw"], extra.get("train"))
        if name == "phys_gbt":
            y = y - x[:, -1]
        model = B.gbt_fit(
            x,
            y,
            learning_rate=conf["learning_rate"],
            max_leaf_nodes=conf["max_leaf_nodes"],
            l2=conf["l2"],
            seed=seed,
        )
        for s in eval_splits:
            b = data.batches[s]
            xs, _, cell, kind, pos = B.gbt_rows(b, b["enc_raw"], extra.get(s))
            pred = model.predict(xs)
            if name == "phys_gbt":
                base_q, base_r = extra["base"][s]
                out[s] = B.gbt_assemble(b, pred, cell, kind, pos, base_q, base_r)
            else:
                out[s] = B.gbt_assemble(b, pred, cell, kind, pos)
    elif name == "gru":
        tr, va = data.batches["train"], data.batches["val"]
        tin, vin = B.gru_inputs(tr, tr["enc"]), B.gru_inputs(va, va["enc"])
        model, best = B.gru_train(
            tin, tr, vin, va, hidden=conf["hidden"], lr=conf["lr"], wd=conf["wd"], seed=seed
        )
        info["val_best"] = best
        for s in eval_splits:
            b = data.batches[s]
            out[s] = B.gru_predict(model, B.gru_inputs(b, b["enc"]), b)
    else:
        raise ValueError(name)
    info["seconds"] = time.time() - t0
    return out, info


_PHYS_CACHE = {}


def phys_features(data, seed):
    """Physics forecasts used by the stacked hybrid: cross-fitted on train (5 folds), fitted
    on all training cells for the other splits. Uses the selected ``phys`` configuration."""
    key = (id(data), seed)
    if key in _PHYS_CACHE:
        return _PHYS_CACHE[key]
    sel = load_cfg(selection_path(CFG))["selected"]["phys"]
    tr = data.batches["train"]
    n = tr["q"].shape[0]
    folds = np.arange(n) % CROSS_FOLDS
    q_tr, r_tr = np.zeros_like(tr["q"]), np.zeros_like(tr["rpt"])
    for f in range(CROSS_FOLDS):
        idx_fit, idx_out = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        sub = {k: v[idx_fit] for k, v in tr.items()}
        spec, params, _ = fit_fleet_model("phys", sel, seed, data, train=sub)
        held = {k: v[idx_out] for k, v in tr.items()}
        q, r, _ = F.forecast(spec, params, _fleet_batch(held), sig_eps=sel["sig_eps"])
        q_tr[idx_out], r_tr[idx_out] = q, r
    spec, params, _ = fit_fleet_model("phys", sel, seed, data)
    base = {"train": (q_tr, r_tr)}
    for s in data.batches:
        if s != "train":
            q, r, _ = F.forecast(
                spec, params, _fleet_batch(data.batches[s]), sig_eps=sel["sig_eps"]
            )
            base[s] = (q, r)
    extra = {"base": base}
    for s, (q, r) in base.items():
        b = data.batches[s]
        q_ref = b["q"][:, D.EARLY_Q][:, -5:].mean(1)
        extra[s] = [
            {"q": (q[i] - q_ref[i])[:, None], "rpt": (r[i] - b["rpt"][i, 1])[:, None]}
            for i in range(q.shape[0])
        ]
    _PHYS_CACHE[key] = extra
    return extra


def save(path, preds, info, conf, data):
    arrays = {}
    for s, (q, r) in preds.items():
        b = data.batches[s]
        e = D.forecast_errors(q, b["q_true"], r, b["rpt_true"])
        arrays[f"{s}_q"] = q
        arrays[f"{s}_rpt"] = r
        arrays[f"{s}_seeds"] = b["seeds"]
        for k, v in e.items():
            arrays[f"{s}_{k}"] = v
    arrays["info"] = json.dumps({"config": conf, **info}, default=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def jobs_for(phase, models, sel):
    out = []
    for m in models:
        if phase == "tune":
            out += [(m, c, 0, None) for c in GRIDS[m]]
        else:
            seeds = (0, 1, 2) if m in STOCHASTIC else (0,)
            sizes = (None,) if phase == "final" else (37, 75)
            out += [(m, sel[m], s, n) for s in seeds for n in sizes]
    return out


def cmd_run(phase, models, worker, workers):
    sel = load_cfg(selection_path(CFG))["selected"] if phase != "tune" else None
    jobs = [j for i, j in enumerate(jobs_for(phase, models, sel)) if i % workers == worker]
    datas = {}
    t0 = time.time()
    for k, (m, conf, seed, n) in enumerate(jobs):
        name = f"{m}__{config_id(conf)}__s{seed}" + (f"__n{n}" if n else "")
        path = out_root(CFG) / phase / f"{name}.npz"
        if path.exists():
            continue
        if n not in datas:
            datas[n] = Data(CFG, n_train=n)
        splits = ["val"] if phase == "tune" else ["val", "test_id", "test_ood"]
        try:
            preds, info = run_model(m, conf, seed, datas[n], splits)
            save(path, preds, info, conf, datas[n])
            v = float(np.mean(np.load(path)["val_rmse"]))
            print(
                f"  {k + 1}/{len(jobs)} {name} val RMSE {v:.3f} ({info['seconds']:.0f}s) "
                f"total {time.time() - t0:.0f}s",
                flush=True,
            )
        except Exception as exc:  # record failures
            print(f"  {k + 1}/{len(jobs)} {name} FAILED {exc!r}", flush=True)
    print(f"worker {worker} finished in {time.time() - t0:.0f} s", flush=True)


def cmd_select():
    rows = {}
    for p in sorted((out_root(CFG) / "tune").glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        z = np.load(p)
        m = p.name.split("__")[0]
        info = json.loads(str(z["info"]))
        rows.setdefault(m, []).append((float(np.mean(z["val_rmse"])), info["config"]))
    selected = {m: min(v, key=lambda x: x[0])[1] for m, v in rows.items()}
    scores = {m: sorted([[s, c] for s, c in v], key=lambda x: x[0]) for m, v in rows.items()}
    selection_path(CFG).write_text(
        json.dumps({"selected": selected, "val_scores": scores}, indent=1) + "\n", encoding="utf-8"
    )
    for m, v in rows.items():
        print(m, round(min(x[0] for x in v), 4), selected[m])


def main(argv=None):
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("command", choices=["tune", "select", "final", "sizes"])
    ap.add_argument("--models", default="")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single-thread", action="store_true")
    a = ap.parse_args(argv)
    CFG = load_cfg(a.config)
    if a.command == "select":
        cmd_select()
    else:
        cmd_run(a.command, [m for m in a.models.split(",") if m], a.worker, a.workers)


CFG = None

if __name__ == "__main__":
    main()
