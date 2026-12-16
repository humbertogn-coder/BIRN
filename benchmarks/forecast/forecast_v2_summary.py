"""Pre-registered analysis of forecast-v2 (rules in docs/FORECAST_V2_PROTOCOL.md).

python benchmarks/forecast/forecast_v2_summary.py configs/forecast/forecast_v2.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = ("val", "test_id", "test_ood", "test2_id", "test2_ood")
HYBRID = ("ude_mlp", "ude_seq", "ude_kan")
BLACK_BOX = ("gbt", "gru", "neural")
BB_ENSEMBLE = ("gru", "neural")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect(directory, size, data, D):
    """single[m][split]: per-cell RMSE averaged over seeds; ens[m][split]: per-cell RMSE of
    the seed-ensemble forecast; qens[m][split]: the seed-ensemble forecast."""
    runs = {}
    for p in sorted(directory.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        parts = p.stem.split("__")
        n = int(parts[2][1:]) if len(parts) > 2 else None
        if n == size:
            runs.setdefault(parts[0], []).append(np.load(p))
    single, ens, qens, n_seeds = {}, {}, {}, {}
    for m, zs in runs.items():
        n_seeds[m] = len(zs)
        single[m] = {s: np.mean([z[f"{s}_rmse"] for z in zs], axis=0) for s in SPLITS}
        qens[m] = {s: np.mean([z[f"{s}_q"] for z in zs], axis=0) for s in SPLITS}
        ens[m] = {
            s: D.forecast_errors(qens[m][s], data.batches[s]["q_true"])["rmse"] for s in SPLITS
        }
    return single, ens, qens, n_seeds


def ensemble_v2(qens, members, data, D):
    q = {s: np.mean([qens[m][s] for m in members], axis=0) for s in SPLITS}
    return {s: D.forecast_errors(q[s], data.batches[s]["q_true"])["rmse"] for s in SPLITS}, q


def mean(x):
    return float(np.mean(x))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("forecast_run_v2s", "run.py")
    summ = _load("forecast_summary_v2s", "forecast_summary.py")
    cfg = run.load_cfg(argv[0])
    root = run.out_root(cfg)
    members = cfg["ensemble_v2"]
    out = {"members": members}
    for size, label in ((None, "full"), (37, "small")):
        data = run.Data(cfg, splits=tuple(cfg["splits"]), n_train=size)
        single, ens, qens, n_seeds = collect(root / "final", size, data, run.D)
        if not single:
            continue
        ev2, _ = ensemble_v2(qens, [m for m in members if m in qens], data, run.D)
        bb = min((m for m in BB_ENSEMBLE if m in ens), key=lambda m: mean(ens[m]["val"]))
        hyb = min((m for m in HYBRID if m in single), key=lambda m: mean(single[m]["val"]))
        box = min((m for m in BLACK_BOX if m in single), key=lambda m: mean(single[m]["val"]))
        res = {"n_seeds": n_seeds, "bb_ensemble": bb, "best_single_hybrid": hyb}
        res["best_single_black_box"] = box
        res["table_single"] = {m: {s: mean(v[s]) for s in SPLITS} for m, v in single.items()}
        res["table_seed_ensemble"] = {
            m: {s: mean(v[s]) for s in SPLITS} for m, v in ens.items() if n_seeds[m] > 1
        }
        res["table_ens_v2"] = {s: mean(ev2[s]) for s in SPLITS}
        c = summ.compare
        if label == "full":
            res["V1"] = c(ev2["test2_id"], single["ude_mlp"]["test2_id"])
            res["V2"] = c(ev2["test2_id"], ens["ude_mlp"]["test2_id"])
            res["V3"] = c(ev2["test2_id"], ens[bb]["test2_id"])
            res["V4"] = c(ev2["test2_ood"], ens[bb]["test2_ood"])
            res["V5"] = c(ev2["test2_ood"], single["ude_mlp"]["test2_ood"])
            res["R1"] = c(single[hyb]["test2_id"], single[box]["test2_id"])
            res["R2"] = c(single[hyb]["test2_ood"], single[box]["test2_ood"])
            res["R3_id"] = c(single[hyb]["test2_id"], single["phys"]["test2_id"])
            res["R3_ood"] = c(single[hyb]["test2_ood"], single["phys"]["test2_ood"])
            sel_full = (hyb, box, bb)
        else:
            h, b, e = sel_full  # representatives chosen on the full-data validation
            res["R5"] = c(single[h]["test2_id"], single[b]["test2_id"])
            res["R5_ensembles"] = c(ev2["test2_id"], ens[e]["test2_id"])
        out[label] = res
    full = out["full"]
    out["outcomes"] = {
        k: full[k]["a_advantage"] for k in ("V1", "V2", "V3", "V4", "V5", "R1", "R2")
    }
    out["outcomes"]["R3"] = full["R3_id"]["a_advantage"] and full["R3_ood"]["a_advantage"]
    if "small" in out:
        out["outcomes"]["R5"] = out["small"]["R5"]["a_advantage"]
    (root / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k, v in out["outcomes"].items():
        print(k, "supported" if v else "not supported")
    for m, t in sorted(full["table_single"].items(), key=lambda x: x[1]["val"]):
        print(
            f"  {m:8s} single val {t['val']:.3f} test2_id {t['test2_id']:.3f} "
            f"test2_ood {t['test2_ood']:.3f}"
        )
    t = full["table_ens_v2"]
    print(
        f"  ens_v2   val {t['val']:.3f} test2_id {t['test2_id']:.3f} test2_ood {t['test2_ood']:.3f}"
    )


if __name__ == "__main__":
    main()
