"""aging-physics-v1: physics knowledge vs data scarcity, extrapolation, mechanisms and noise.

Protocol: docs/AGING_PROTOCOL.md. Configuration: configs/aging/aging_physics_v1.json.

Usage (repository root)::

    python benchmarks/aging/run.py --part calibrate [--worker 0 --workers 2]
    python benchmarks/aging/run.py --part run --worker 0 --workers 2   # resumable
    python benchmarks/aging/run.py --part summary

``calibrate`` uses the calibration cells (a different data seed), never the experiment's
cells, and only their validation split: it selects the Adam learning rates and measures
cost. ``run`` executes the frozen design; every trained model is evaluated once on every
test set. ``summary`` aggregates and applies the pre-registered decision rules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if "--single-thread" in sys.argv:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "aging" / "aging_physics_v1.json"

from birn.aging.fitting import (  # noqa: E402
    CellData,
    FitConfig,
    evaluate,
    forecast,
    latent_prior_sd,
    train,
)
from birn.aging.generator import TRUE_PARAMETERS, add_noise, make_cell_set  # noqa: E402
from birn.aging.models import MechanisticModel, make_model  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402

SET_ORDER = ("train", "val", "id", "temperature", "current", "kinetics", "unmodelled")
LEVELS = ("low", "medium", "high")
BLACK_BOX = ("gru", "lstm", "neural_ode")
START = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ===================================================================================== data
def build_sets(cfg: dict, calibration: bool) -> dict:
    base = cfg["calibration_data_seed" if calibration else "data_seed"]
    specs = {**cfg["pools"], **cfg["test_sets"]}
    return {
        name: make_cell_set({**spec, "name": name}, cfg["n_cycles"], base + spec["seed_offset"])
        for name, spec in specs.items()
    }


def noisy(cfg: dict, cells, level: str, replicate: int, set_name: str) -> CellData:
    sigma = cfg["noise_levels"][level]
    seed = (
        cfg["seeds"]["noise"]
        + 100 * LEVELS.index(level)
        + 10 * replicate
        + SET_ORDER.index(set_name)
    )
    q, eps = add_noise(cells, sigma["capacity"], sigma["inefficiency"], seed)
    c = cells.conditions
    cond = np.stack([c.temperature, c.charge_rate, c.discharge_rate], axis=1)
    return CellData(cond, q, eps)


def subset_indices(cfg: dict, fraction: float, replicate: int, n_pool: int) -> np.ndarray:
    """Nested subsets: the first ``round(f * n_pool)`` cells (at least 1) of a fixed
    permutation per replicate."""
    perm = np.random.default_rng(cfg["seeds"]["subset"] + replicate).permutation(n_pool)
    return np.sort(perm[: max(1, round(fraction * n_pool))])


def fit_config(cfg: dict, name: str, learning_rate: float | None = None) -> FitConfig:
    spec = cfg["models"][name]
    lr = learning_rate if learning_rate is not None else spec.get("learning_rate") or 1e-2
    return FitConfig(
        steps=spec["steps"],
        learning_rate=lr,
        eval_every=spec["eval_every"],
        optimizer=spec["optimizer"],
        context=cfg["context"],
        **cfg["fit_defaults"],
    )


# =========================================================================== identifiability
def _labels(theta) -> list[str]:
    leaves, _ = jax.tree_util.tree_flatten_with_path(theta)
    labels = []
    for path, leaf in leaves:
        name = "/".join(str(getattr(p, "key", getattr(p, "idx", p))) for p in path)
        size = int(np.size(leaf))
        labels += [name] if size == 1 else [f"{name}[{i}]" for i in range(size)]
    return labels


def fisher_summary(model, params, data: CellData, sigma: dict) -> dict:
    """Gauss-Newton Fisher information of the global parameters (per-cell latents fixed)."""
    flat, unravel = ravel_pytree(params["theta"])
    z = params["z"]
    cond, q, eps = jnp.asarray(data.cond), jnp.asarray(data.q), jnp.asarray(data.eps)

    def residuals(x):
        pred = jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(
            unravel(x), z, cond, data.n_cycles
        )
        return jnp.concatenate(
            [
                ((pred["Q"] - q) / sigma["capacity"]).ravel(),
                ((pred["eps"] - eps) / sigma["inefficiency"]).ravel(),
            ]
        )

    jac = np.asarray(jax.jacfwd(residuals)(flat))
    labels = _labels(params["theta"])
    used = np.linalg.norm(jac, axis=0) > 0.0  # BIRN stores one entry it never uses
    unused = [lab for lab, u in zip(labels, used, strict=True) if not u]
    jac, labels = jac[:, used], [lab for lab, u in zip(labels, used, strict=True) if u]
    info = jac.T @ jac
    eigval, eigvec = np.linalg.eigh(info)
    cov = np.linalg.pinv(info, rcond=1e-14)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    out = {
        "n_parameters": len(labels),
        "unused_parameters": unused,
        "eigenvalues": eigval.tolist(),
        "condition_number": float(eigval[-1] / max(eigval[0], 1e-300)),
        "standard_errors": dict(zip(labels, se.tolist(), strict=True)),
    }
    weakest = eigvec[:, 0]
    top = np.argsort(-np.abs(weakest))[:4]
    out["weakest_direction"] = {labels[i]: float(weakest[i]) for i in top}
    return out


# ================================================================================ execution
def count_global(theta) -> int:
    return int(sum(np.size(leaf) for leaf in jax.tree_util.tree_leaves(theta)))


def evaluate_all(model, params, cfg, sets, level, replicate, fit_cfg):
    results, eval_time = {}, 0.0
    for name in cfg["test_sets"]:
        data = noisy(cfg, sets[name], level, replicate, name)
        t0 = time.perf_counter()
        pred, z = forecast(model, params, data, fit_cfg)
        eval_time += time.perf_counter() - t0
        results[name] = evaluate(pred, sets[name], cfg["context"], z)
    return results, eval_time


def run_training_job(job, cfg, sets, models, calibration=False, learning_rate=None):
    name, level, fraction, rep = job["model"], job["noise"], job["fraction"], job["replicate"]
    model = models.setdefault(name, make_model(name))
    fit_cfg = fit_config(cfg, name, learning_rate)
    pool = noisy(cfg, sets["train"], level, rep, "train")
    idx = subset_indices(cfg, fraction, rep, pool.n_cells)
    train_data = pool.subset(idx)
    val = noisy(cfg, sets["val"], level, rep, "val")
    params, info = train(
        model, train_data, val, sets["val"].capacity, fit_cfg, seed=cfg["seeds"]["model"] + rep
    )
    row = {
        **job,
        "n_train_cells": len(idx),
        "learning_rate": fit_cfg.learning_rate if fit_cfg.optimizer == "adam" else None,
        "optimizer": fit_cfg.optimizer,
        "failed": info["failed"],
        "best_validation": info.get("best_validation"),
        "best_step": info.get("best_step"),
        "train_wall_s": info["wall_time_s"],
        "compile_s": info["compile_time_s"],
        "history": info["history"],
        "n_global_parameters": count_global(params["theta"]),
        "latent_dim": model.latent_dim,
    }
    if info["failed"]:
        return row
    row["parameters"] = model.describe(params["theta"])
    prior = latent_prior_sd(params)
    row["latent_prior_sd"] = None if prior is None else prior.tolist()
    if calibration:
        return row
    row["test"], row["eval_wall_s"] = evaluate_all(model, params, cfg, sets, level, rep, fit_cfg)
    if fit_cfg.optimizer == "lbfgs" and name in ("mechanistic", "birn_physics"):
        t0 = time.perf_counter()
        row["fisher"] = fisher_summary(model, params, train_data, cfg["noise_levels"][level])
        row["fisher_wall_s"] = time.perf_counter() - t0
    return row


def run_oracle_job(job, cfg, sets, models):
    model = models.setdefault("oracle", MechanisticModel())
    params = {"theta": MechanisticModel.true_parameters(TRUE_PARAMETERS)}
    fit_cfg = fit_config(cfg, "mechanistic")
    prior = np.full(3, cfg["oracle"]["prior_sd"])
    results = {}
    for name in cfg["test_sets"]:
        data = noisy(cfg, sets[name], job["noise"], job["replicate"], name)
        pred, z = forecast(model, params, data, fit_cfg, prior_sd=prior)
        results[name] = evaluate(pred, sets[name], cfg["context"], z)
    return {**job, "failed": False, "test": results, "parameters": model.describe(params["theta"])}


def all_jobs(cfg: dict) -> list[dict]:
    jobs = []
    for block in cfg["design"]:
        for rep in cfg["replicates"]:
            jobs.append(
                {
                    "id": f"oracle|{block['noise']}|{rep}",
                    "model": "oracle",
                    "noise": block["noise"],
                    "fraction": None,
                    "replicate": rep,
                }
            )
        for fraction in block["fractions"]:
            for rep in cfg["replicates"]:
                for name in cfg["models"]:
                    jobs.append(
                        {
                            "id": f"{name}|{block['noise']}|{fraction}|{rep}",
                            "model": name,
                            "noise": block["noise"],
                            "fraction": fraction,
                            "replicate": rep,
                        }
                    )
    # Oracle rows are listed once per noise level even if the level has several fractions.
    seen, unique = set(), []
    for job in jobs:
        if job["id"] not in seen:
            seen.add(job["id"])
            unique.append(job)
    return unique


def read_rows(out: Path) -> list[dict]:
    rows = []
    for path in sorted(out.glob("results_w*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def run(cfg, out, worker, workers, calibration):
    sets = build_sets(cfg, calibration)
    models: dict = {}
    path = out / f"results_w{worker}.jsonl"
    budget = cfg["budget"]["wall_seconds_per_worker"]
    if calibration:
        sel = cfg["learning_rate_selection"]
        jobs = []
        for name, spec in cfg["models"].items():
            grid = sel["grid"] if spec["optimizer"] == "adam" else [None]
            for lr in grid:
                jobs.append(
                    {
                        "id": f"{name}|lr{lr}",
                        "model": name,
                        "noise": sel["noise"],
                        "fraction": sel["fraction"],
                        "replicate": sel["replicate"],
                        "lr": lr,
                    }
                )
    else:
        jobs = all_jobs(cfg)
    done = {row["id"] for row in read_rows(out)}
    mine = [job for i, job in enumerate(jobs) if i % workers == worker and job["id"] not in done]
    log(f"worker {worker}/{workers}: {len(mine)} jobs to run ({len(done)} already done)")
    for job in mine:
        if time.perf_counter() - START > budget:
            log(f"budget of {budget} s reached; stopping")
            return
        t0 = time.perf_counter()
        if job["model"] == "oracle":
            row = run_oracle_job(job, cfg, sets, models)
        else:
            row = run_training_job(job, cfg, sets, models, calibration, job.get("lr"))
        row["job_wall_s"] = time.perf_counter() - t0
        with path.open("a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
        shown = (
            row.get("test", {}).get("id", {}).get("capacity_rmse_pp", row.get("best_validation"))
        )
        log(
            f"{job['id']}: {'FAILED' if row['failed'] else f'{shown:.3f}'} "
            f"({row['job_wall_s']:.0f} s)"
        )
    write_manifest(
        out / f"manifest_w{worker}.json",
        metadata=run_metadata(REPO),
        config=cfg,
        calibration=calibration,
        wall_seconds=time.perf_counter() - START,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--part", choices=["calibrate", "run", "summary"], required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--single-thread", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    calibration = args.part == "calibrate"
    out = (
        REPO
        / "artifacts"
        / "aging"
        / (cfg["experiment_id"] + ("_calibration" if calibration else ""))
    )
    out.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import aging_summary

        aging_summary.main(cfg, out, read_rows(out))
        return
    run(cfg, out, args.worker, args.workers, calibration)


if __name__ == "__main__":
    main()
