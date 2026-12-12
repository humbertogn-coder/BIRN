"""Pre-registered analysis of criticism-v1 (rules in docs/CRITICISM_PROTOCOL.md).

python benchmarks/criticism/criticism_summary.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_KINDS = ("plating", "cracking")
DETECT_GAIN = 0.15
RMSE_GAIN = 0.20
MAX_FALSE_ALARM = 0.10
PRIMARY = ("basic", "library_stat")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def world_table(rows, thresholds):
    """(kind, strategy, budget) -> {seed: metrics averaged over noise replicates}."""
    acc = {}
    for r in rows:
        if "failed" in r:
            continue
        key = (r["kind"], r["strategy"], r["budget"])
        thr = thresholds[str(r["budget"])]
        m = {}
        for obs, e in r["sets"].items():
            for stat in ("library_stat", "relax_stat", "misfit"):
                m[f"detect|{obs}|{stat}"] = float(e[stat] > thr[obs][r["strategy"]][stat])
            if "extrapolation_rmse" in e:
                for model, errs in e["extrapolation_rmse"].items():
                    m[f"rmse|{obs}|{model}"] = float(np.mean(errs))
        acc.setdefault(key, {}).setdefault(r["seed"], []).append(m)
    out = {}
    for key, per in acc.items():
        out[key] = {
            seed: {k: float(np.mean([x[k] for x in ms])) for k in ms[0]} for seed, ms in per.items()
        }
    return out


def paired(tab, metric, kind, budget, a, b):
    ra, rb = tab.get((kind, a[0], budget), {}), tab.get((kind, b[0], budget), {})
    seeds = sorted(set(ra) & set(rb))
    xa = np.array([ra[s][a[1] or metric] for s in seeds])
    xb = np.array([rb[s][b[1] or metric] for s in seeds])
    return xa, xb


def compare(xa, xb, higher, rel, resamples=10000, seed=2026121299):
    diff = xa - xb
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, (resamples, diff.size))].mean(axis=1)
    lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    ma, mb = float(xa.mean()), float(xb.mean())
    if higher:
        a_adv, b_adv = ma - mb >= DETECT_GAIN and lo > 0, mb - ma >= DETECT_GAIN and hi < 0
    else:
        a_adv = ma <= (1 - rel) * mb and hi < 0
        b_adv = mb <= (1 - rel) * ma and lo > 0
    return {
        "n": int(diff.size),
        "mean_a": ma,
        "mean_b": mb,
        "ci": [lo, hi],
        "a_advantage": bool(a_adv),
        "b_advantage": bool(b_adv),
    }


def false_alarm(tab, strategy, budget, key):
    vals = [m[key] for m in tab.get(("sei", strategy, budget), {}).values()]
    return float(np.mean(vals)) if vals else None


def design_question(tab, cfg, a_strategy, b_strategy):
    key = f"detect|{PRIMARY[0]}|{PRIMARY[1]}"
    comps = []
    for kind in OUT_KINDS:
        for budget in cfg["budgets"]:
            xa, xb = paired(tab, key, kind, budget, (a_strategy, None), (b_strategy, None))
            c = compare(xa, xb, True, None)
            c["false_alarm_a"] = false_alarm(tab, a_strategy, budget, key)
            c["false_alarm_b"] = false_alarm(tab, b_strategy, budget, key)
            c["a_advantage"] = c["a_advantage"] and c["false_alarm_a"] <= MAX_FALSE_ALARM
            comps.append({"kind": kind, "budget": budget, **c})
    wins = sum(c["a_advantage"] for c in comps)
    losses = sum(c["b_advantage"] for c in comps)
    outcome = "supported" if wins >= 4 and losses == 0 else "not supported"
    return {"comparisons": comps, "a_advantages": wins, "b_advantages": losses, "outcome": outcome}


def measure_vs_design(tab, cfg):
    comps = []
    for kind in OUT_KINDS:
        for budget in cfg["budgets"]:
            xa, xb = paired(
                tab,
                None,
                kind,
                budget,
                ("conventional", "detect|diag|library_stat"),
                ("criticism", "detect|basic|library_stat"),
            )
            comps.append({"kind": kind, "budget": budget, **compare(xa, xb, True, None)})
    a = sum(c["a_advantage"] for c in comps)
    b = sum(c["b_advantage"] for c in comps)
    if a >= 4:
        outcome = "measuring (diagnostics) beats designing"
    elif b >= 4:
        outcome = "designing beats measuring"
    else:
        outcome = "no clear difference"
    return {
        "comparisons": comps,
        "diag_conventional_advantages": a,
        "basic_criticism_advantages": b,
        "outcome": outcome,
    }


def relaxed_extrapolation(tab, cfg):
    comps = []
    for kind in OUT_KINDS:
        for budget in (2, 4):
            xa, xb = paired(
                tab,
                None,
                kind,
                budget,
                ("criticism", "rmse|basic|relaxed"),
                ("criticism", "rmse|basic|textbook"),
            )
            comps.append({"kind": kind, "budget": budget, **compare(xa, xb, False, RMSE_GAIN)})
    wins = sum(c["a_advantage"] for c in comps)
    return {
        "comparisons": comps,
        "a_advantages": wins,
        "outcome": "supported" if wins >= 3 else "not supported",
    }


def means(tab):
    out = {}
    for (kind, s, b), per in tab.items():
        keys = next(iter(per.values())).keys()
        out[f"{kind}|{s}|{b}"] = {k: float(np.mean([m[k] for m in per.values()])) for k in keys}
        out[f"{kind}|{s}|{b}"]["n_worlds"] = len(per)
    return out


def localisation(rows):
    out = {}
    for r in rows:
        if "failed" in r:
            continue
        for obs, e in r["sets"].items():
            out.setdefault(f"{r['kind']}|{obs}", Counter())[e["best_extension"]] += 1
    return {k: dict(v) for k, v in out.items()}


def summarise(cfg, rows, calib):
    tab = world_table(rows, calib["thresholds"])
    return {
        "rows": len(rows),
        "failed": sum("failed" in r for r in rows),
        "Q1_criticism_vs_conventional": design_question(tab, cfg, "criticism", "conventional"),
        "Q2_criticism_vs_d_optimal": design_question(tab, cfg, "criticism", "d_optimal"),
        "Q3_measure_vs_design": measure_vs_design(tab, cfg),
        "Q4_relaxed_extrapolation": relaxed_extrapolation(tab, cfg),
        "means": means(tab),
        "localisation": localisation(rows),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("criticism_run_s", "run.py")
    cal = _load("criticism_cal_s", "criticism_calibrate.py")
    cfg = run.load_config(argv[0])
    calib = json.loads(cal.calibration_path(cfg).read_text(encoding="utf-8"))
    directory = run.out_dir(cfg, "evaluation")
    rows = run.read_rows(directory)
    out = summarise(cfg, rows, calib)
    (directory / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for q in (
        "Q1_criticism_vs_conventional",
        "Q2_criticism_vs_d_optimal",
        "Q3_measure_vs_design",
        "Q4_relaxed_extrapolation",
    ):
        print(q, "->", out[q]["outcome"])


if __name__ == "__main__":
    main()
