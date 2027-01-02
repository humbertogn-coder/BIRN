"""Calibration of criticism-v1 on calibration SEI worlds (in-family, no missing mechanism).

Fixes the detection thresholds: the 95th percentile, per budget, observation set and design
strategy, of each statistic (library, relaxation, block misfit) over calibration SEI
campaigns (8 worlds x 5 noise replicates). Thresholds pooled over strategies gave unequal
false alarms (0-15 %), so each design is calibrated to its own 5 % (size-matched power
comparison). Also reports the pooled thresholds, noise estimates and timing.

    python benchmarks/criticism/criticism_calibrate.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STATS = ("library_stat", "relax_stat", "misfit")
FALSE_ALARM = 0.05


def _runner():
    spec = importlib.util.spec_from_file_location("criticism_run_c", HERE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def calibration_path(cfg):
    return (
        ROOT / "configs" / "criticism" / f"{cfg['experiment'].replace('-', '_')}_calibration.json"
    )


def calibrate(cfg, rows):
    ok = [r for r in rows if "failed" not in r and r["kind"] == "sei"]
    out = {
        "rows": len(rows),
        "failed": sum("failed" in r for r in rows),
        "n_sei": len(ok),
        "false_alarm": FALSE_ALARM,
        "thresholds": {},
        "false_alarm_by_strategy": {},
    }
    out["pooled_false_alarm_by_strategy"] = {}
    for b in cfg["budgets"]:
        sub = [r for r in ok if r["budget"] == b]
        out["thresholds"][str(b)] = {}
        for obs in ("basic", "diag"):
            pooled = {
                s: float(np.quantile([r["sets"][obs][s] for r in sub], 1 - FALSE_ALARM))
                for s in STATS
            }
            out["thresholds"][str(b)][obs] = {}
            for strat in cfg["strategies"]:
                ss = [r for r in sub if r["strategy"] == strat]
                out["thresholds"][str(b)][obs][strat] = {
                    s: float(np.quantile([r["sets"][obs][s] for r in ss], 1 - FALSE_ALARM))
                    for s in STATS
                }
                out["pooled_false_alarm_by_strategy"][f"{b}|{obs}|{strat}"] = {
                    s: float(np.mean([r["sets"][obs][s] > pooled[s] for r in ss])) for s in STATS
                }
    ratio_q = [r["noise_hat"]["q"] / 5e-4 for r in ok]
    ratio_e = [r["noise_hat"]["eps"] / 1e-5 for r in ok]
    out["noise_ratio"] = {
        "q": [float(np.quantile(ratio_q, x)) for x in (0.05, 0.5, 0.95)],
        "eps": [float(np.quantile(ratio_e, x)) for x in (0.05, 0.5, 0.95)],
    }
    conv = [c for r in ok for s in r["sets"].values() for c in s["converged"].values()]
    out["all_starts_converged"] = float(np.mean(np.array(conv) == cfg["fit"]["starts"]))
    out["seconds_per_campaign"] = float(np.mean([r["seconds"] for r in ok]))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _runner()
    cfg = run.load_config(argv[0])
    rows = run.read_rows(run.out_dir(cfg, "calibration"))
    out = calibrate(cfg, rows)
    calibration_path(cfg).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
