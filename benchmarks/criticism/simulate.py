"""PyBaMM simulations for criticism-v1 (run with the PyBaMM environment).

    python benchmarks/criticism/simulate.py CONFIG --phase calibration|evaluation \
        --strategies conventional[,d_optimal,...] [--targets] --worker K --workers N

Each simulated cell is stored as ``artifacts/criticism/<experiment>/cells/<phase>/
<seed>_<strategy>_<cell>.npz`` (resumable: existing files are skipped). Designs other than
``conventional`` are read from ``configs/criticism/<experiment>_designs.json``.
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
        "criticism_truth", ROOT / "src" / "birn" / "criticism" / "truth.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def worlds(cfg, phase):
    spec = cfg["worlds"][phase]
    out, i = [], 0
    for kind, count in spec["types"]:
        for _ in range(count):
            out.append({"kind": kind, "seed": spec["seed_base"] + i})
            i += 1
    return out


def cell_dir(cfg, phase):
    return ROOT / "artifacts" / "criticism" / cfg["experiment"] / "cells" / phase


def protocols(cfg, strategy):
    if strategy == "conventional":
        return [[k] * 4 for k in cfg["conventional_matrix"]]
    path = ROOT / "configs" / "criticism" / f"{cfg['experiment'].replace('-', '_')}_designs.json"
    designs = json.loads(path.read_text(encoding="utf-8"))
    return designs["strategies"][strategy]["sequences"]


def jobs(cfg, phase, strategies, targets):
    out = []
    for w in worlds(cfg, phase):
        for s in strategies:
            for c, levels in enumerate(protocols(cfg, s)[: cfg["max_cells"]]):
                out.append(("cell", w["kind"], w["seed"], s, c, tuple(levels)))
        if targets:
            for t in range(2):
                out.append(("target", w["kind"], w["seed"], "target", t, ()))
    return out


def path_for(cfg, phase, job):
    _, _, seed, strategy, c, _ = job
    return cell_dir(cfg, phase) / f"{seed}_{strategy}_{c}.npz"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--phase", choices=["calibration", "evaluation"], required=True)
    ap.add_argument("--strategies", default="conventional")
    ap.add_argument("--targets", action="store_true")
    ap.add_argument("--kinds", default=None, help="comma-separated world types to include")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    truth = _truth()
    directory = cell_dir(cfg, args.phase)
    directory.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs(cfg, args.phase, args.strategies.split(","), args.targets)
    if args.kinds:
        all_jobs = [j for j in all_jobs if j[1] in args.kinds.split(",")]
    mine = [j for i, j in enumerate(all_jobs) if i % args.workers == args.worker]
    todo = [j for j in mine if not path_for(cfg, args.phase, j).exists()]
    print(f"{args.phase}: worker {args.worker}: {len(todo)} of {len(mine)} to simulate", flush=True)
    t0 = time.time()
    for i, job in enumerate(todo):
        kind_job, kind, seed, strategy, c, levels = job
        world = truth.sample_world(kind, seed)
        try:
            if kind_job == "cell":
                mult = truth.cell_multipliers(seed, cfg["max_cells"])[c]
                out = truth.simulate_cell(world, list(levels), mult)
                out["levels"] = np.array(levels)
                out["multipliers"] = mult
            else:
                temp, rate = truth.TARGETS[c]
                out = truth.simulate_target(world, temp, rate)
            out["failed"] = False
        except Exception as exc:  # record, do not stop the worker
            out = {"failed": True, "error": repr(exc)[:500]}
        out["world"] = json.dumps(world)
        tmp = path_for(cfg, args.phase, job).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(path_for(cfg, args.phase, job))
        print(
            f"  {i + 1}/{len(todo)} {kind} {seed} {strategy} {c} "
            f"{'FAILED' if out['failed'] else 'ok'} {time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"worker {args.worker} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
