"""Campaign fits for criticism-v1 (JAX environment).

    python benchmarks/criticism/run.py CONFIG --phase calibration|evaluation \
        --worker K --workers N [--single-thread]

A campaign is (world, strategy, budget B, noise replicate r): the first B simulated cells
of that strategy with measurement noise drawn per (world, strategy, replicate, cell), so
budgets are nested. Two observation sets: ``basic`` (capacities, inefficiencies, RPT
capacities) and ``diag`` (basic + voltage-curve diagnostics). Results are appended to
``artifacts/criticism/<experiment>/<phase>/results_w<K>.jsonl`` (resumable).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _configure_threads(argv):
    if "--single-thread" in argv:
        os.environ["XLA_FLAGS"] = (
            "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        )
        os.environ.setdefault("OMP_NUM_THREADS", "1")


_configure_threads(sys.argv)

from birn.criticism import inference as inf  # noqa: E402
from birn.criticism import reduced as rd  # noqa: E402

TARGETS = ((5.0, 0.65), (45.0, 0.3))
TARGET_CYCLES = 150
DIAG_NOISE = (5e-4, 2.6e-3, 1e-3)  # LLI, LAM_NE, LAM_PE scatter measured on calibration SEI cells


def _sim_module():
    spec = importlib.util.spec_from_file_location(
        "criticism_simulate", ROOT / "benchmarks" / "criticism" / "simulate.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SIM = _sim_module()


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_dir(cfg, phase):
    return ROOT / "artifacts" / "criticism" / cfg["experiment"] / phase


def jobs(cfg, phase, kinds=None):
    out = []
    reps = cfg["noise_replicates"][phase]
    for w in SIM.worlds(cfg, phase):
        if kinds and w["kind"] not in kinds:
            continue
        for s in cfg["strategies"]:
            for b in cfg["budgets"]:
                for r in range(reps):
                    out.append((w["kind"], w["seed"], s, b, r))
    return out


def job_id(job):
    return "|".join(str(x) for x in job)


def _rmse(pred, truth):
    return float(100.0 * np.sqrt(np.mean((pred - truth) ** 2)))


def run_campaign(cfg, phase, job, diagnostics):
    kind, seed, strategy, budget, rep = job
    t_start = time.time()
    cdir = SIM.cell_dir(cfg, phase)
    s_idx = cfg["strategies"].index(strategy)
    cells, levels = [], []
    for c in range(budget):
        npz = np.load(cdir / f"{seed}_{strategy}_{c}.npz")
        if bool(npz["failed"]) or not bool(npz["complete"]):
            return {"id": job_id(job), "failed": f"cell {c} simulation incomplete"}
        clean = inf.cell_arrays(npz)
        rng = np.random.default_rng([seed, s_idx, rep, c])
        cells.append(inf.add_noise(clean, rng))
        levels.append(clean["levels"])
    events = np.stack([rd.events_for_levels(lv) for lv in levels])
    noise = inf.estimate_noise(cells)
    fit_seed = int(np.random.SeedSequence([seed, s_idx, budget, rep]).generate_state(1)[0])
    targets = None
    if phase == "evaluation":
        truth = []
        for t in range(len(TARGETS)):
            z = np.load(cdir / f"{seed}_target_{t}.npz")
            q = np.asarray(z["qd"]) / inf.NOMINAL_AH
            truth.append(q - q[0])
        targets = truth
    row = {
        "id": job_id(job),
        "kind": kind,
        "seed": seed,
        "strategy": strategy,
        "budget": budget,
        "replicate": rep,
        "noise_hat": noise,
        "sets": {},
    }
    fcfg = cfg["fit"]
    for obs in ("basic", "diag"):
        diag = obs == "diag"
        data = inf.data_vectors(cells, diag, diagnostics)
        scales = [noise["q"], noise["eps"], noise["rpt"], *(DIAG_NOISE if diag else ())]
        fits = {}
        for k in inf.MODEL_KINDS:
            if k[4:] in rd.DIAG_ONLY and not diag:
                continue
            steps = fcfg["relaxed_max_steps"] if k == "relaxed" else fcfg["max_steps"]
            fits[k] = inf.fit(
                k,
                events,
                data,
                scales,
                diag=diag,
                n_starts=fcfg["starts"],
                seed=fit_seed,
                max_steps=steps,
            )
        tb = fits["textbook"]
        ext = {k: f["cost"] for k, f in fits.items() if k.startswith("ext_")}
        best_ext = min(ext, key=ext.get)
        n_q = data[0].size
        entry = {
            "costs": {k: f["cost"] for k, f in fits.items()},
            "converged": {k: f["converged"] for k, f in fits.items()},
            "relax_stat": tb["cost"] - fits["relaxed"]["cost"],
            "library_stat": tb["cost"] - ext[best_ext],
            "best_extension": best_ext[4:],
            "library_gains": {k[4:]: tb["cost"] - v for k, v in ext.items()},
            "misfit": inf.block_misfit(tb["resid"][:n_q].reshape(budget, -1)),
            "textbook": {
                n: float(v)
                for n, v in zip(rd.PARAM_NAMES, tb["x"][: len(rd.PARAM_NAMES)], strict=True)
            },
        }
        if diag:
            entry["diagnostics_last"] = {
                k: float(np.mean(v[:, -1]))
                for k, v in zip(("lli", "lam_ne", "lam_pe"), data[3:], strict=True)
            }
        if targets is not None:
            rm = {}
            for name in ("textbook", "relaxed", f"ext_{best_ext[4:]}"):
                f = fits[name]
                errs = []
                for (temp, rate), truth in zip(TARGETS, targets, strict=True):
                    ev = rd.events_for_target(temp, rate, truth.size)[None]
                    pred = np.asarray(f["fade"](f["x"], ev))[0]
                    errs.append(_rmse(pred - pred[0], truth))
                rm["best_extension" if name.startswith("ext_") else name] = errs
            entry["extrapolation_rmse"] = rm
        row["sets"][obs] = entry
    row["seconds"] = round(time.time() - t_start, 2)
    return row


def done_ids(directory):
    ids = set()
    for p in directory.glob("results_w*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def read_rows(directory):
    rows = []
    for p in sorted(directory.glob("results_w*.jsonl")):
        rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--phase", choices=["calibration", "evaluation"], required=True)
    ap.add_argument("--kinds", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single-thread", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    diagnostics = inf.Diagnostics(
        dict(np.load(ROOT / "artifacts" / "criticism" / "ocp_okane2022.npz"))
    )
    directory = out_dir(cfg, args.phase)
    directory.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs(cfg, args.phase, args.kinds.split(",") if args.kinds else None)
    mine = [j for i, j in enumerate(all_jobs) if i % args.workers == args.worker]
    done = done_ids(directory)
    todo = [j for j in mine if job_id(j) not in done]
    print(f"{args.phase}: worker {args.worker}: {len(todo)} of {len(mine)} campaigns", flush=True)
    path = directory / f"results_w{args.worker}.jsonl"
    t0 = time.time()
    for i, job in enumerate(todo):
        try:
            row = run_campaign(cfg, args.phase, job, diagnostics)
        except Exception as exc:  # record failures, keep going
            row = {"id": job_id(job), "failed": repr(exc)[:500]}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
    print(f"worker {args.worker} finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
