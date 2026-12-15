"""Runner for hybrid-v1.

    python benchmarks/hybrid/run.py CONFIG calibrate --worker K --workers N [--single-thread]
    python benchmarks/hybrid/run.py CONFIG select                 # freeze LRs and choices
    python benchmarks/hybrid/run.py CONFIG evaluate --worker K --workers N [--single-thread]

Calibration: every model at budget M, 100 % data, nominal noise, 3 seeds x 3 learning rates,
calibration data pool (different data seed, no test sets). Selection fixes, per model and
problem, the learning rate and, per problem, the model chosen from each comparison set (by
median validation error). Evaluation: 5 new seeds on the evaluation pool, 7 data slots (6
training fractions at nominal noise + 100 % at high noise), every model at budget M and the
chosen models at budget S. One JSON line per (model, problem, budget) job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _threads(argv):
    if "--single-thread" in argv:
        os.environ["XLA_FLAGS"] = (
            "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        )
        os.environ.setdefault("OMP_NUM_THREADS", "1")


_threads(sys.argv)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from birn.hybrid import models as M  # noqa: E402
from birn.hybrid import problems as P  # noqa: E402
from birn.hybrid import train as T  # noqa: E402

COMPARISON_SETS = {
    "chem_A": M.CHEM_A,
    "base_A": M.BASELINES_A,
    "chem_B": M.CHEM_B,
    "base_B": M.BASELINES_B,
    "chem_all": M.CHEM_A + M.CHEM_B + M.CHEM_C,
    "base_all": M.BASELINES_A + M.BASELINES_B + M.BASELINES_C,
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_dir(cfg):
    return ROOT / "artifacts" / "hybrid" / cfg["experiment"]


def selection_path(cfg):
    return ROOT / "configs" / "hybrid" / f"{cfg['experiment'].replace('-', '_')}_selection.json"


def _data_seed(name, offset):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 100000 + offset


def make_data(cfg, problem, phase):
    """Standardised pools. Returns dict of float32 arrays and scalars."""
    pc = cfg["pool"]
    rng = np.random.default_rng(_data_seed(problem.name, cfg[phase]["data_seed_offset"]))
    xtr, ytr = problem.sample(pc["train"], rng)
    xva, yva = problem.sample(pc["val"], rng)
    out = {}
    if phase == "evaluation":
        out["x_te"], out["y_te"] = problem.sample(pc["test_id"], rng)
        out["x_ood"], out["y_ood"] = problem.sample(pc["test_ood"], rng, "ood")
    mu, sd = xtr.mean(0), xtr.std(0)
    ym, ys = ytr.mean(), ytr.std()
    z = lambda x: ((x - mu) / sd).astype(np.float32)  # noqa: E731
    levels = [cfg["noise"]["nominal"], cfg["noise"]["high"]]
    ytrs, yvas = [], []
    for lvl in levels:
        ytrs.append((ytr + lvl * ys * rng.standard_normal(ytr.size) - ym) / ys)
        yvas.append((yva + lvl * ys * rng.standard_normal(yva.size) - ym) / ys)
    out.update(
        {
            "x_tr": z(xtr),
            "y_tr": np.asarray(ytrs, np.float32),
            "x_va": z(xva),
            "y_va": np.asarray(yvas, np.float32),
            "ym": ym,
            "ys": ys,
        }
    )
    for k in ("x_te", "x_ood"):
        if k in out:
            out[k] = z(out[k])
    return out


def slots(cfg, phase):
    """List of (n_train, noise index)."""
    n = cfg["pool"]["train"]
    if phase == "calibration":
        return [(n, 0)]
    return [(round(f * n), 0) for f in cfg["fractions"]] + [(n, 1)]


def run_job(cfg, phase, model, problem, budget, lrs):
    """lrs: list of learning rates to run (calibration) or [chosen lr]."""
    t0 = time.time()
    data = make_data(cfg, problem, phase)
    seeds = cfg[phase]["seeds"]
    sl = slots(cfg, phase)
    width, n_params = M.width_for_budget(model, problem.d, cfg["budgets"][budget])
    init, apply, aux = M.build(model, problem.d, width)
    runner, evaluate = T.make_runner(init, apply, cfg["steps"])
    runs = [(s, k, lr) for lr in lrs for s in seeds for k in range(len(sl))]
    n_va_pool = cfg["pool"]["val"]
    n_tr = np.array([sl[k][0] for _, k, _ in runs])
    n_va = np.maximum(20, np.minimum(n_va_pool, n_tr // 4))
    noise_idx = np.array([sl[k][1] for _, k, _ in runs])
    perm_tr = np.stack(
        [np.random.default_rng([s, 1]).permutation(cfg["pool"]["train"]) for s, _, _ in runs]
    )
    perm_va = np.stack([np.random.default_rng([s, 2]).permutation(n_va_pool) for s, _, _ in runs])
    keys = jnp.stack([jax.random.PRNGKey(s) for s, _, _ in runs])
    t_c = time.time()
    best_p, best_v, best_step, curve, stats = runner(
        keys,
        jnp.asarray([lr for _, _, lr in runs], jnp.float32),
        jnp.asarray(noise_idx),
        jnp.asarray(perm_tr),
        jnp.asarray(perm_va),
        jnp.asarray(n_tr),
        jnp.asarray(n_va),
        jnp.asarray(data["x_tr"]),
        jnp.asarray(data["y_tr"]),
        jnp.asarray(data["x_va"]),
        jnp.asarray(data["y_va"]),
    )
    jax.block_until_ready(best_v)
    train_seconds = time.time() - t_c
    row = {
        "id": f"{phase}|{model}|{problem.name}|{budget}",
        "phase": phase,
        "model": model,
        "problem": problem.name,
        "budget": budget,
        "width": width,
        "n_params": n_params,
        "runs": [{"seed": s, "slot": k, "lr": lr} for s, k, lr in runs],
        "val": np.asarray(best_v).tolist(),
        "best_step": np.asarray(best_step).tolist(),
        "curve": np.asarray(curve).tolist(),
        **{k: np.asarray(v).tolist() for k, v in stats.items()},
    }
    if phase == "evaluation":
        for split, xk, yk in (("test_id", "x_te", "y_te"), ("test_ood", "x_ood", "y_ood")):
            pred = np.asarray(evaluate(best_p, jnp.asarray(data[xk]))) * data["ys"] + data["ym"]
            row[split] = T.nmse(pred, data[yk], float(np.var(data["y_te"]))).tolist()
        a = jax.vmap(aux, in_axes=(0, None))(best_p, jnp.asarray(data["x_te"][:500]))
        row["aux"] = {k: np.asarray(v).tolist() for k, v in a.items()}
    row["seconds"] = round(time.time() - t0, 2)
    row["train_seconds"] = round(train_seconds, 2)
    return row


def read_rows(directory, phase):
    rows = []
    for p in sorted(directory.glob(f"{phase}_w*.jsonl")):
        rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows


def jobs_for(cfg, phase):
    if phase == "calibration":
        return [(m, p, "M") for p in P.PROBLEMS for m in M.ALL_MODELS]
    sel = load(selection_path(cfg))
    jobs = [(m, p, "M") for p in P.PROBLEMS for m in M.ALL_MODELS]
    for p in P.PROBLEMS:
        chosen = sorted({sel["chosen"][p][s] for s in ("chem_A", "base_A", "chem_all", "base_all")})
        jobs += [(m, p, "S") for m in chosen]
    return jobs


def cmd_run(cfg, phase, worker, workers, extra_lrs=None):
    directory = out_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{phase}_w{worker}.jsonl"
    done = {r["id"] for r in read_rows(directory, phase)}
    sel = load(selection_path(cfg)) if phase == "evaluation" else None
    jobs = [j for i, j in enumerate(jobs_for(cfg, phase)) if i % workers == worker]
    suffix = "" if not extra_lrs else "|lr" + ",".join(str(x) for x in extra_lrs)
    todo = [j for j in jobs if f"{phase}|{j[0]}|{j[1]}|{j[2]}{suffix}" not in done]
    print(f"{phase} worker {worker}: {len(todo)} of {len(jobs)} jobs", flush=True)
    t0 = time.time()
    for i, (model, pname, budget) in enumerate(todo):
        if phase == "calibration":
            lrs = extra_lrs or cfg["learning_rates_initial"]
        else:
            lrs = [sel["lr"][pname][model]]
        try:
            row = run_job(cfg, phase, model, P.PROBLEMS[pname], budget, lrs)
            row["id"] += suffix
        except Exception as exc:  # record and continue
            row = {"id": f"{phase}|{model}|{pname}|{budget}{suffix}", "failed": repr(exc)[:500]}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"  {i + 1}/{len(todo)} {model} {pname} {budget} "
            f"{row.get('seconds', 'FAILED')}s total {time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"worker {worker} finished in {time.time() - t0:.0f} s", flush=True)


def cmd_select(cfg):
    """Merge every calibration row of a (model, problem) by learning rate and seed."""
    all_rows = read_rows(out_dir(cfg), "calibration")
    rows = [r for r in all_rows if "failed" not in r]
    lrs = cfg["learning_rates"]
    vals = {}
    for r in rows:
        for run, v in zip(r["runs"], r["val"], strict=True):
            key = (r["problem"], r["model"])
            vals.setdefault(key, {}).setdefault(run["lr"], []).append(v)
    score, lr_choice = {}, {}
    for (p, m), by_lr in vals.items():
        missing = [lr for lr in lrs if lr not in by_lr]
        if missing:
            raise SystemExit(f"calibration incomplete for {m} {p}: {missing}")
        med = [np.median(np.where(np.isfinite(by_lr[lr]), by_lr[lr], np.inf)) for lr in lrs]
        k = int(np.argmin(med))
        lr_choice.setdefault(p, {})[m] = lrs[k]
        score.setdefault(p, {})[m] = float(med[k])
    chosen = {
        p: {s: min(ms, key=lambda m, p=p: score[p][m]) for s, ms in COMPARISON_SETS.items()}
        for p in score
    }
    out = {
        "lr": lr_choice,
        "val_median": score,
        "chosen": chosen,
        "n_rows": len(rows),
        "failed": len(all_rows) - len(rows),
    }
    selection_path(cfg).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for p, c in chosen.items():
        print(p, c)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("command", choices=["calibrate", "select", "evaluate"])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single-thread", action="store_true")
    ap.add_argument("--extra-lrs", default=None, help="calibration only: comma-separated LRs")
    a = ap.parse_args(argv)
    cfg = load(a.config)
    if a.command == "select":
        cmd_select(cfg)
    else:
        extra = [float(x) for x in a.extra_lrs.split(",")] if a.extra_lrs else None
        phase = "calibration" if a.command == "calibrate" else "evaluation"
        cmd_run(cfg, phase, a.worker, a.workers, extra)


if __name__ == "__main__":
    main()
