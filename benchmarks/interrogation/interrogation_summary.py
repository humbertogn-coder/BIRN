"""Pre-registered analysis of interrogation-v1 (decision rules Q1-Q4).

Usage: python benchmarks/interrogation/interrogation_summary.py CONFIG

Reads evaluation rows, the frozen calibration (thresholds and primary BIRN variant) and
writes ``summary.json`` next to the results. Rules: ``docs/INTERROGATION_PROTOCOL.md``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EA_UNIT = 50.0
KINDS = ("known", "partial", "unknown")
MISSPECIFIED = ("partial", "unknown")
DECISION_BUDGETS = (2, 4)
RELATIVE = 0.20  # continuous metrics: >= 20 % lower mean
ABSOLUTE = 0.10  # rates and probabilities: >= 0.10 higher mean
MAX_FALSE_ALARM = 0.10
# metric -> (higher_is_better, kinds, optimised strategy used in Q2)
METRICS = {
    "p_true": (True, KINDS, "ds_optimal"),
    "ea_err": (False, KINDS, "d_optimal"),
    "rmse": (False, KINDS, "d_optimal"),
    "detect": (True, MISSPECIFIED, "ds_optimal"),
}
TARGET_LEVELS = {"p_true": 0.9, "ea_err": 5.0, "rmse": 1.0, "detect": 0.8}


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------- row metrics
def row_metrics(row: dict, calib: dict) -> dict:
    best = row["textbook"][row["best"]]
    true = row["true"]
    errs = [EA_UNIT * abs(best["theta"][k] - true[k]) for k in ("Ea_s", "Ea_o")]
    cover = [abs(best["theta"][k] - true[k]) <= 1.645 * best["se"][k] for k in ("Ea_s", "Ea_o")]
    truth = row["hypothesis"] if row["kind"] == "known" else "base"
    out = {
        "p_true": row["posterior"][truth],
        "ea_err": float(np.mean(errs)),
        "ea_s_err": errs[0],
        "ea_o_err": errs[1],
        "ea_cover": float(np.mean(cover)),
        "ea_s_se": EA_UNIT * best["se"]["Ea_s"],
        "ea_o_se": EA_UNIT * best["se"]["Ea_o"],
        "log_ks_err": abs(best["theta"]["log_ks"] - true["log_ks"]),
        "log_ko_err": abs(best["theta"]["log_ko"] - true["log_ko"]),
        "rmse": row["bma_rmse"],
        "rmse_targets": row["bma_rmse_targets"],
        "crosstalk_prob": row["posterior"]["crosstalk"] + row["posterior"]["crosstalk_no_plating"],
        "misfit": best["misfit"],
        "seconds": row["seconds"],
    }
    thr = calib["thresholds"][str(row["budget"])]
    out["detect_misfit"] = float(best["misfit"] > thr["misfit"])
    if "birn" in row:
        costs = [f["cost"] for f in row["textbook"].values() if f["cost"] is not None]
        for v, fit in row["birn"].items():
            stat = None if fit["cost"] is None else min(costs) - fit["cost"]
            out[f"relax_{v}"] = stat
            out[f"detect_relax_{v}"] = float(stat is not None and stat > thr[f"relax_{v}"])
            out[f"birn_rmse_{v}"] = fit["rmse"]
            out[f"birn_rmse_targets_{v}"] = fit["rmse_targets"]
        out["detect"] = out[f"detect_relax_{calib['birn_primary']}"]
    return out


def table(rows, calib):
    """(kind, strategy, budget, noise) -> {seed: metrics}"""
    out = {}
    for r in rows:
        if "failed" in r:
            continue
        key = (r["kind"], r["strategy"], r["budget"], r["noise"])
        out.setdefault(key, {})[r["seed"]] = row_metrics(r, calib)
    return out


# --------------------------------------------------------------------- comparisons
def paired(tab, metric, kind, budget, a, b, noise="medium"):
    ra, rb = tab.get((kind, a, budget, noise), {}), tab.get((kind, b, budget, noise), {})
    seeds = sorted(set(ra) & set(rb))
    xa = np.array([ra[s][metric] for s in seeds], dtype=float)
    xb = np.array([rb[s][metric] for s in seeds], dtype=float)
    return xa, xb


def bootstrap_ci(diff, resamples, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, (resamples, diff.size))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def compare(xa, xb, higher_is_better, resamples, seed):
    """Advantage of A over B (and of B over A) by the pre-registered criterion."""
    diff = xa - xb
    lo, hi = bootstrap_ci(diff, resamples, seed)
    ma, mb = float(xa.mean()), float(xb.mean())
    if higher_is_better:
        a_adv = (ma - mb >= ABSOLUTE) and lo > 0
        b_adv = (mb - ma >= ABSOLUTE) and hi < 0
    else:
        a_adv = (ma <= (1 - RELATIVE) * mb) and hi < 0
        b_adv = (mb <= (1 - RELATIVE) * ma) and lo > 0
    return {
        "n": int(diff.size),
        "mean_a": ma,
        "mean_b": mb,
        "ci_diff": [lo, hi],
        "a_advantage": bool(a_adv),
        "b_advantage": bool(b_adv),
    }


def false_alarm(tab, strategy, budget, key="detect"):
    vals = [m[key] for m in tab.get(("known", strategy, budget, "medium"), {}).values() if key in m]
    return float(np.mean(vals)) if vals else None


def design_question(tab, boot, pick_a, b_strategy):
    """Shared machinery of Q1 and Q2. ``pick_a(metric)`` gives strategy A for a metric."""
    comps = []
    for metric, (higher, kinds, _) in METRICS.items():
        a = pick_a(metric)
        for kind in kinds:
            for budget in DECISION_BUDGETS:
                xa, xb = paired(tab, metric, kind, budget, a, b_strategy)
                c = compare(xa, xb, higher, boot["resamples"], boot["seed"])
                if metric == "detect":  # an advantage needs acceptable false alarms
                    fa_a, fa_b = false_alarm(tab, a, budget), false_alarm(tab, b_strategy, budget)
                    c["false_alarm_a"], c["false_alarm_b"] = fa_a, fa_b
                    c["a_advantage"] = (
                        c["a_advantage"] and fa_a is not None and (fa_a <= MAX_FALSE_ALARM)
                    )
                    c["b_advantage"] = (
                        c["b_advantage"] and fa_b is not None and (fa_b <= MAX_FALSE_ALARM)
                    )
                comps.append(
                    {"metric": metric, "kind": kind, "budget": budget, "a": a, "b": b_strategy, **c}
                )
    n = len(comps)
    wins = sum(c["a_advantage"] for c in comps)
    losses = sum(c["b_advantage"] for c in comps)
    mis = [c for c in comps if c["kind"] in MISSPECIFIED]
    known = [c for c in comps if c["kind"] == "known"]
    wins_mis = sum(c["a_advantage"] for c in mis)
    wins_known = sum(c["a_advantage"] for c in known)
    if wins >= np.ceil(2 * n / 3) and wins_mis >= np.ceil(len(mis) / 2):
        outcome = "supported"
    elif wins_known >= np.ceil(2 * len(known) / 3):
        outcome = "supported only in correctly specified worlds"
    else:
        outcome = "not supported"
    return {
        "comparisons": comps,
        "n": n,
        "a_advantages": wins,
        "b_advantages": losses,
        "a_advantages_misspecified": wins_mis,
        "n_misspecified": len(mis),
        "a_advantages_known": wins_known,
        "n_known": len(known),
        "outcome": outcome,
    }


def q3_birn(tab, calib, boot):
    v = calib["birn_primary"]
    comps = []
    for kind in MISSPECIFIED:
        for budget in (4, 8):
            xa, _ = paired(tab, f"birn_rmse_{v}", kind, budget, "d_optimal", "d_optimal")
            _, xt = paired(tab, "rmse", kind, budget, "d_optimal", "d_optimal")
            c = compare(xa, xt, False, boot["resamples"], boot["seed"])
            comps.append({"kind": kind, "budget": budget, "variant": v, **c})
    wins = sum(c["a_advantage"] for c in comps)
    return {
        "comparisons": comps,
        "a_advantages": wins,
        "outcome": "supported" if wins >= 3 else "not supported",
    }


def q4_detection(tab, calib, boot):
    v = calib["birn_primary"]
    comps = []
    for kind in MISSPECIFIED:
        for budget in (4, 8):
            xa, xb = [], []
            for s in ("random", "d_optimal", "ds_optimal"):
                a_, _ = paired(tab, f"detect_relax_{v}", kind, budget, s, s)
                _, m_ = paired(tab, "detect_misfit", kind, budget, s, s)
                xa.append(a_)
                xb.append(m_)
            xa, xb = np.concatenate(xa), np.concatenate(xb)
            c = compare(xa, xb, True, boot["resamples"], boot["seed"])
            comps.append({"kind": kind, "budget": budget, **c})
    wins = sum(c["a_advantage"] for c in comps)
    return {
        "comparisons": comps,
        "a_advantages": wins,
        "outcome": "supported" if wins >= 3 else "not supported",
    }


def cells_needed(tab, strategies, budgets):
    out = {}
    for metric, (higher, kinds, _) in METRICS.items():
        for kind in kinds:
            for s in strategies:
                need = None
                for b in budgets:
                    vals = [m[metric] for m in tab.get((kind, s, b, "medium"), {}).values()]
                    if not vals:
                        continue
                    mean = float(np.mean(vals))
                    good = (
                        mean >= TARGET_LEVELS[metric] if higher else (mean <= TARGET_LEVELS[metric])
                    )
                    if good:
                        need = b
                        break
                out[f"{metric}|{kind}|{s}"] = need
    return out


def means_table(
    tab,
    keys=(
        "p_true",
        "ea_err",
        "ea_cover",
        "ea_s_se",
        "rmse",
        "detect",
        "detect_misfit",
        "crosstalk_prob",
        "seconds",
    ),
):
    out = {}
    for (kind, s, b, noise), per in tab.items():
        out[f"{kind}|{s}|{b}|{noise}"] = {
            k: float(np.mean([m[k] for m in per.values() if m.get(k) is not None]))
            for k in keys
            if any(m.get(k) is not None for m in per.values())
        }
        out[f"{kind}|{s}|{b}|{noise}"]["n"] = len(per)
        if per and "rmse_targets" in next(iter(per.values())):
            out[f"{kind}|{s}|{b}|{noise}"]["rmse_targets"] = np.mean(
                [m["rmse_targets"] for m in per.values()], axis=0
            ).tolist()
    return out


def summarise(cfg, rows, calib) -> dict:
    boot = cfg["bootstrap"]
    tab = table(rows, calib)
    q1 = design_question(tab, boot, lambda metric: "random", "constant")
    q2 = design_question(tab, boot, lambda metric: METRICS[metric][2], "random")
    return {
        "rows": len(rows),
        "failed": sum("failed" in r for r in rows),
        "birn_primary": calib["birn_primary"],
        "thresholds": calib["thresholds"],
        "Q1_random_vs_constant": q1,
        "Q2_optimised_vs_random": q2,
        "Q3_birn_vs_textbook": q3_birn(tab, calib, boot),
        "Q4_relaxation_vs_misfit_detection": q4_detection(tab, calib, boot),
        "false_alarms": {
            f"{s}|{b}": {
                "relax": false_alarm(tab, s, b),
                "misfit": false_alarm(tab, s, b, "detect_misfit"),
            }
            for s in cfg["strategies"]
            for b in cfg["budgets"]
        },
        "cells_needed": cells_needed(tab, cfg["strategies"], cfg["budgets"]),
        "means": means_table(tab),
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    runner = _load("interrogation_runner", "run.py")
    calibration = _load("interrogation_calibration", "interrogation_calibrate.py")
    cfg = runner.load_config(argv[0])
    calib = json.loads(calibration.calibration_path(cfg).read_text(encoding="utf-8"))
    directory = runner.out_dir(cfg, "evaluation")
    rows = runner.read_rows(directory)
    out = summarise(cfg, rows, calib)
    (directory / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for q in ("Q1_random_vs_constant", "Q2_optimised_vs_random"):
        r = out[q]
        print(
            f"{q}: {r['outcome']} ({r['a_advantages']}/{r['n']} advantages, "
            f"{r['a_advantages_misspecified']}/{r['n_misspecified']} misspecified, "
            f"{r['b_advantages']} reversed)"
        )
    for q in ("Q3_birn_vs_textbook", "Q4_relaxation_vs_misfit_detection"):
        print(f"{q}: {out[q]['outcome']} ({out[q]['a_advantages']}/4)")


if __name__ == "__main__":
    main()
