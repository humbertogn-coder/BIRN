"""POST HOC analysis of aging-physics-v1 (not part of the frozen protocol or its rules).

The frozen loss uses fixed scales equal to the medium noise level for every noise level.
This script repeats the high-noise block (10 training cells, 5 replicates) for the oracle,
the mechanistic model, BIRN-Physics and the Neural ODE with the loss scaled by the true
high-noise standard deviations, to separate the effect of the loss weighting from that of the
physics. GRU and LSTM were not re-run.

Usage: python benchmarks/aging/posthoc_noise_scales.py
Output: artifacts/aging/aging-physics-v1/posthoc_high_noise_true_scales.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("aging_run", HERE / "run.py")
R = importlib.util.module_from_spec(_spec)
sys.modules["aging_run"] = R
_spec.loader.exec_module(R)

import birn.aging.fitting as fitting  # noqa: E402

OUT = R.REPO / "artifacts" / "aging" / "aging-physics-v1"
SETS = ("id", "temperature", "current", "kinetics")


def main():
    cfg = json.loads(R.CONFIG.read_text())
    sets = R.build_sets(cfg, calibration=False)
    fitting.S_Q = cfg["noise_levels"]["high"]["capacity"]
    fitting.S_EPS = cfg["noise_levels"]["high"]["inefficiency"]
    fitting._CACHE.clear()
    runs = {}
    for name in ("oracle", "mechanistic", "birn_physics", "neural_ode"):
        for rep in cfg["replicates"]:
            job = {
                "id": f"{name}|high|0.1|{rep}",
                "model": name,
                "noise": "high",
                "fraction": 0.1,
                "replicate": rep,
            }
            row = (
                R.run_oracle_job(job, cfg, sets, {})
                if name == "oracle"
                else R.run_training_job(job, cfg, sets, {})
            )
            runs.setdefault(name, []).append({s: row["test"][s]["capacity_rmse_pp"] for s in SETS})
            print(name, rep, runs[name][-1], flush=True)
    means = {n: {s: float(np.mean([r[s] for r in v])) for s in SETS} for n, v in runs.items()}
    (OUT / "posthoc_high_noise_true_scales.json").write_text(
        json.dumps({"runs": runs, "means": means}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
