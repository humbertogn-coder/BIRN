"""Pre-registered analysis of forecast-v1 (rules in docs/FORECAST_PROTOCOL.md).

python benchmarks/forecast/forecast_summary.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from birn.forecast import data as D

HERE = Path(__file__).resolve().parent
GAIN = 0.10
BOOT = 10000
GROUPS = {
    "hybrid": ("ude_mlp", "ude_kan", "ude_sparse", "ude_seq", "phys_gbt", "ens_hybrid"),
    "non_hybrid": ("curve", "phys", "gbt", "gru", "neural"),
    "black_box": ("gbt", "gru", "neural"),
    "physics": ("phys",),
}
METRICS = ("rmse", "mae", "end_abs", "rpt_rmse")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect(directory, size=None):
    """model -> split -> metric -> per-cell values averaged over seeds; and seed-ensemble."""
    runs = {}
    for p in sorted(directory.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        parts = p.stem.split("__")
        n = int(parts[3][1:]) if len(parts) > 3 else None
        if n != size:
            continue
        runs.setdefault(parts[0], []).append(np.load(p))
    out, ens = {}, {}
    for m, zs in runs.items():
        out[m], ens[m] = {}, {}
        for s in ("val", "test_id", "test_ood"):
            if f"{s}_rmse" not in zs[0]:
                continue
            out[m][s] = {k: np.mean([z[f"{s}_{k}"] for z in zs], axis=0) for k in METRICS}
            out[m][s]["seeds"] = zs[0][f"{s}_seeds"]
            ens[m][s] = {
                "q": np.mean([z[f"{s}_q"] for z in zs], axis=0),
                "rpt": np.mean([z[f"{s}_rpt"] for z in zs], axis=0),
            }
        out[m]["n_seeds"] = len(zs)
    return out, ens


def add_hybrid_ensemble(res, ens, data):
    """``ens_hybrid``: mean forecast of the seed-ensembles of the five hybrid models."""
    members = [m for m in GROUPS["hybrid"][:5] if m in ens]
    if len(members) < 2:
        return
    res["ens_hybrid"] = {"n_seeds": 1, "members": members}
    ens["ens_hybrid"] = {}
    for s in ("val", "test_id", "test_ood"):
        q = np.mean([ens[m][s]["q"] for m in members], axis=0)
        r = np.mean([ens[m][s]["rpt"] for m in members], axis=0)
        ens["ens_hybrid"][s] = {"q": q, "rpt": r}
        b = data.batches[s]
        e = D.forecast_errors(q, b["q_true"], r, b["rpt_true"])
        res["ens_hybrid"][s] = {k: e[k] for k in METRICS}
        res["ens_hybrid"][s]["seeds"] = b["seeds"]


def best_of(res, group):
    avail = [m for m in GROUPS[group] if m in res]
    return min(avail, key=lambda m: float(np.mean(res[m]["val"]["rmse"])))


def compare(a, b, seed=0):
    """A vs B per cell (lower is better): advantage if mean(A) <= 0.9 mean(B) and the 95 %
    bootstrap CI of mean(A - B) is below 0; reversed symmetrically."""
    d = a - b
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (BOOT, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    ma, mb = float(a.mean()), float(b.mean())
    return {
        "n": int(d.size),
        "mean_a": ma,
        "mean_b": mb,
        "ratio": ma / mb,
        "ci_diff": [float(lo), float(hi)],
        "a_advantage": bool(ma <= (1 - GAIN) * mb and hi < 0),
        "b_advantage": bool(mb <= (1 - GAIN) * ma and lo > 0),
    }


def summarise(res, res_small):
    hyb, non = best_of(res, "hybrid"), best_of(res, "non_hybrid")
    bb = best_of(res, "black_box")
    out = {"selected": {"hybrid": hyb, "non_hybrid": non, "black_box": bb}}
    for split in ("test_id", "test_ood"):
        out[f"F1F2_{split}"] = compare(res[hyb][split]["rmse"], res[non][split]["rmse"])
        out[f"F3_{split}"] = compare(res[hyb][split]["rmse"], res["phys"][split]["rmse"])
        out[f"F4_{split}"] = compare(res[hyb][split]["rmse"], res[bb][split]["rmse"])
    out["F1"] = out["F1F2_test_id"]["a_advantage"]
    out["F2"] = out["F1F2_test_ood"]["a_advantage"]
    out["F3"] = out["F3_test_id"]["a_advantage"] and out["F3_test_ood"]["a_advantage"]
    out["F4"] = out["F4_test_id"]["a_advantage"] and out["F4_test_ood"]["a_advantage"]
    if res_small:
        out["F5_vs_black_box"] = compare(
            res_small[hyb]["test_id"]["rmse"], res_small[bb]["test_id"]["rmse"]
        )
        out["F5_vs_phys"] = compare(
            res_small[hyb]["test_id"]["rmse"], res_small["phys"]["test_id"]["rmse"]
        )
        out["F5"] = out["F5_vs_black_box"]["a_advantage"]
    out["table"] = {
        m: {
            s: {k: float(np.mean(v[k])) for k in METRICS}
            for s, v in r.items()
            if isinstance(v, dict)
        }
        for m, r in res.items()
    }
    out["pairwise_test_id"] = {
        f"{a}_vs_{b}": compare(res[a]["test_id"]["rmse"], res[b]["test_id"]["rmse"])
        for a in res
        for b in res
        if a < b
    }
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("forecast_run_s", "run.py")
    cfg = run.load_cfg(argv[0])
    root = run.out_root(cfg)
    data = run.Data(cfg)
    res, ens = collect(root / "final")
    add_hybrid_ensemble(res, ens, data)
    res_small, res_mid = {}, {}
    if (root / "sizes").exists():
        res_small, ens_small = collect(root / "sizes", size=37)
        res_mid, ens_mid = collect(root / "sizes", size=75)
        for r, e, n in ((res_small, ens_small, 37), (res_mid, ens_mid, 75)):
            add_hybrid_ensemble(r, e, run.Data(cfg, n_train=n))
    out = summarise(res, res_small)
    out["seed_ensemble"] = {}
    for m, by_split in ens.items():
        if m not in res or res[m]["n_seeds"] < 2:
            continue
        out["seed_ensemble"][m] = {
            s: float(np.mean(run.D.forecast_errors(v["q"], data.batches[s]["q_true"])["rmse"]))
            for s, v in by_split.items()
        }
    if res_mid:
        out["sizes_table"] = {
            n: {m: float(np.mean(r[m]["test_id"]["rmse"])) for m in r}
            for n, r in ((37, res_small), (75, res_mid), (len(data.batches["train"]["seeds"]), res))
        }
    (root / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("selected", out["selected"])
    for k in ("F1", "F2", "F3", "F4", "F5"):
        if k in out:
            print(k, "supported" if out[k] else "not supported")
    for m, t in sorted(out["table"].items(), key=lambda x: x[1]["test_id"]["rmse"]):
        print(
            f"  {m:11s} val {t['val']['rmse']:.3f} test_id {t['test_id']['rmse']:.3f} "
            f"test_ood {t['test_ood']['rmse']:.3f} rpt_id {t['test_id']['rpt_rmse']:.3f}"
        )


if __name__ == "__main__":
    main()
