"""Calibration of interrogation-v1 on calibration worlds only (seed base 99100).

Fixes, before any evaluation world is simulated:

* detection thresholds per budget: the (1 - false_alarm) quantile, over calibration
  *known* worlds and all strategies, of (a) the relaxation statistic
  ``min_h cost_h - cost_BIRN`` (how much better a relaxed BIRN-Physics fits than the best
  textbook hypothesis) for each BIRN variant and (b) the block misfit statistic of the
  maximum-posterior textbook hypothesis;
* the primary BIRN-Physics variant, by the rule stated before calibration: the variant with
  the lower mean extrapolation RMSE over calibration partial + unknown worlds, all strategies,
  budgets 4 and 8 (D-0041);
* convergence and timing checks.

Usage: python benchmarks/interrogation/interrogation_calibrate.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load_runner():
    spec = importlib.util.spec_from_file_location("interrogation_runner", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def relax_statistic(row, variant):
    birn = row.get("birn", {}).get(variant)
    costs = [f["cost"] for f in row["textbook"].values() if f["cost"] is not None]
    if birn is None or birn["cost"] is None or not costs:
        return None
    return min(costs) - birn["cost"]


def misfit_of_best(row):
    return row["textbook"][row["best"]]["misfit"]


def calibration_path(cfg) -> Path:
    name = cfg["experiment"].replace("-", "_")
    return ROOT / "configs" / "interrogation" / f"{name}_calibration.json"


def calibrate(cfg, rows) -> dict:
    alpha = cfg["detection"]["false_alarm"]
    ok = [r for r in rows if "failed" not in r]
    out = {
        "rows": len(rows),
        "failed": len(rows) - len(ok),
        "false_alarm": alpha,
        "thresholds": {},
        "convergence": {},
        "timing": {},
        "birn_variant_rule": {},
    }
    known = [r for r in ok if r["kind"] == "known"]
    for b in cfg["budgets"]:
        sub = [r for r in known if r["budget"] == b]
        entry = {"n": len(sub)}
        for v in cfg["fit"]["birn_variants"]:
            vals = [x for x in (relax_statistic(r, v) for r in sub) if x is not None]
            entry[f"relax_{v}"] = float(np.quantile(vals, 1.0 - alpha))
        entry["misfit"] = float(np.quantile([misfit_of_best(r) for r in sub], 1.0 - alpha))
        out["thresholds"][str(b)] = entry
    mis = [r for r in ok if r["kind"] in ("partial", "unknown") and r["budget"] in (4, 8)]
    means = {
        v: float(np.mean([r["birn"][v]["rmse"] for r in mis])) for v in cfg["fit"]["birn_variants"]
    }
    out["birn_variant_rule"] = {
        "mean_rmse_pp": means,
        "n": len(mis),
        "textbook_bma_mean_rmse_pp": float(np.mean([r["bma_rmse"] for r in mis])),
    }
    out["birn_primary"] = min(means, key=means.get)
    # convergence: every start converged, and spread of start costs
    conv = [f["converged"] for r in ok for f in r["textbook"].values()]
    spread = [
        f["start_cost_spread"]
        for r in ok
        for f in r["textbook"].values()
        if f["start_cost_spread"] is not None
    ]
    out["convergence"] = {
        "textbook_fits": len(conv),
        "textbook_all_starts_converged": float(
            np.mean([c == cfg["fit"]["textbook_starts"] for c in conv])
        ),
        "textbook_start_spread_gt_1": float(np.mean(np.array(spread) > 1.0)),
        "birn_all_starts_converged": {
            v: float(np.mean([r["birn"][v]["converged"] == cfg["fit"]["birn_starts"] for r in ok]))
            for v in cfg["fit"]["birn_variants"]
        },
    }
    out["timing"] = {
        str(b): float(np.mean([r["seconds"] for r in ok if r["budget"] == b]))
        for b in cfg["budgets"]
    }
    ratio_q = [r["noise_hat"][0] / cfg["noise"][r["noise"]][0] for r in ok]
    ratio_e = [r["noise_hat"][1] / cfg["noise"][r["noise"]][1] for r in ok]
    out["noise_estimate_ratio"] = {
        "capacity": {
            "median": float(np.median(ratio_q)),
            "p05": float(np.quantile(ratio_q, 0.05)),
            "p95": float(np.quantile(ratio_q, 0.95)),
        },
        "inefficiency": {
            "median": float(np.median(ratio_e)),
            "p05": float(np.quantile(ratio_e, 0.05)),
            "p95": float(np.quantile(ratio_e, 0.95)),
        },
    }
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    runner = _load_runner()
    cfg = runner.load_config(argv[0])
    rows = runner.read_rows(runner.out_dir(cfg, "calibration"))
    n_jobs = len(runner.jobs(cfg, "calibration"))
    if len(rows) < n_jobs:
        raise SystemExit(f"calibration incomplete: {len(rows)}/{n_jobs}")
    out = calibrate(cfg, rows)
    path = calibration_path(cfg)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
