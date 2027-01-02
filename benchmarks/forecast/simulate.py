"""Generate the forecast-v1 PyBaMM fleet (run with the PyBaMM environment).

    python benchmarks/forecast/simulate.py CONFIG --worker K --workers N

One ``.npz`` per cell in ``artifacts/forecast/<experiment>/cells/<split>/<seed>.npz``;
existing files are skipped (resumable). Splits are generated in ``generation_order`` and
interleaved across workers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _truth():
    spec = importlib.util.spec_from_file_location(
        "forecast_truth", ROOT / "src" / "birn" / "forecast" / "truth.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(cfg):
    out = []
    for split in cfg["generation_order"]:
        s = cfg["splits"][split]
        out += [(split, s["kind"], s["seed_base"] + i) for i in range(s["n"])]
    return out


def cell_path(cfg, split, seed):
    return ROOT / "artifacts" / "forecast" / cfg["experiment"] / "cells" / split / f"{seed}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    truth = _truth()
    jobs = [c for i, c in enumerate(cells(cfg)) if i % a.workers == a.worker]
    todo = [c for c in jobs if not cell_path(cfg, c[0], c[2]).exists()]
    print(f"worker {a.worker}: {len(todo)} of {len(jobs)} cells to simulate", flush=True)
    t0 = time.time()
    for i, (split, kind, seed) in enumerate(todo):
        cell = truth.sample_cell(seed, kind)
        try:
            out = truth.simulate_cell(cell)
            out["failed"] = False
        except Exception as exc:  # record and continue
            out = {
                "failed": True,
                "error": repr(exc)[:500],
                "cell": json.dumps(cell),
                "complete": False,
            }
        path = cell_path(cfg, split, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path)
        print(
            f"  {i + 1}/{len(todo)} {split} {seed} "
            f"{'FAILED' if out['failed'] else ('ok' if out['complete'] else 'INCOMPLETE')} "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"worker {a.worker} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
