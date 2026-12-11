"""Runner for interrogation-v1 (batch design comparison).

Usage (from the repository root):

    python benchmarks/interrogation/run.py designs   CONFIG          # write the frozen designs
    python benchmarks/interrogation/run.py run       CONFIG --phase calibration|evaluation \
        --worker K --workers N [--single-thread]
    python benchmarks/interrogation/run.py status    CONFIG --phase ...

Each campaign: one world, one strategy, one budget B and one noise level. The truth is
simulated for the 8 cells of the strategy's design and the first B cells are used, so
budgets are nested. Results are appended (resumable) to
``artifacts/interrogation/<experiment>/<phase>/results_w<K>.jsonl``.
"""

from __future__ import annotations

import argparse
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

from birn.interrogation import design as dz  # noqa: E402
from birn.interrogation import generators as g  # noqa: E402
from birn.interrogation import inference as inf  # noqa: E402
from birn.interrogation.models import PARAM_NAMES, birn_describe  # noqa: E402

HYPOTHESIS_NAMES = tuple(g.HYPOTHESES)
NOISE_INDEX = {"low": 0, "medium": 1, "high": 2}
KINETIC = ("log_ks", "Ea_s", "log_kp", "Ea_p", "alpha", "log_ko", "Ea_o", "log_gamma", "logit_phi")


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def out_dir(cfg, phase) -> Path:
    return ROOT / "artifacts" / "interrogation" / cfg["experiment"] / phase


def design_path(cfg) -> Path:
    return (
        ROOT / "configs" / "interrogation" / f"{cfg['experiment'].replace('-', '_')}_designs.json"
    )


# --------------------------------------------------------------------------- worlds
def worlds(cfg, phase) -> list[dict]:
    spec = cfg["worlds"][phase]
    base = spec["seed_base"]
    out, i = [], 0
    for hyp in HYPOTHESIS_NAMES:
        for _ in range(spec["known_per_hypothesis"]):
            out.append({"kind": "known", "hypothesis": hyp, "seed": base + i})
            i += 1
    for kind in ("partial", "unknown"):
        for _ in range(spec[kind]):
            out.append({"kind": kind, "hypothesis": None, "seed": base + i})
            i += 1
    return out


# --------------------------------------------------------------------------- designs
def compute_designs(cfg) -> dict:
    dcfg = cfg["design"]
    thetas = dz.prior_draws(dcfg["prior_draws"], dcfg["prior_seed"])
    t0 = time.time()
    info = dz.cell_information(thetas)
    seqs = g.all_level_sequences()
    const_idx = np.array([int(np.flatnonzero((seqs == k).all(axis=1))[0]) for k in range(9)])
    out = {
        "prior_draws": dcfg["prior_draws"],
        "prior_seed": dcfg["prior_seed"],
        "information_seconds": round(time.time() - t0, 1),
        "levels": g.LEVELS,
        "strategies": {},
    }
    p0 = np.diag(1.0 / dz.PRIOR_SD**2)

    def crit(idx, kind):
        return float(dz._criterion(p0 + info[:, idx].sum(axis=1), kind).mean())

    for name, kind, cand in (
        ("d_optimal", "d", None),
        ("ds_optimal", "ds", None),
        ("constant_d", "d", const_idx),
    ):
        sub = info if cand is None else info[:, cand]
        chosen, values = dz.greedy_design(sub, kind, dcfg["max_cells"])
        idx = chosen if cand is None else [int(cand[c]) for c in chosen]
        out["strategies"][name] = {"sequences": seqs[idx].tolist(), "criterion": values}
    const = [int(const_idx[k]) for k in dz.CONSTANT_MATRIX[: dcfg["max_cells"]]]
    out["strategies"]["constant"] = {"sequences": seqs[const].tolist()}
    # criteria of every fixed design at each budget (D and Ds), for reporting
    out["criteria"] = {}
    for name, entry in out["strategies"].items():
        idx = [
            int(np.flatnonzero((seqs == np.array(s)).all(axis=1))[0]) for s in entry["sequences"]
        ]
        out["criteria"][name] = {
            str(b): {"d": crit(idx[:b], "d"), "ds": crit(idx[:b], "ds")} for b in cfg["budgets"]
        }
    rs = {str(b): {"d": [], "ds": []} for b in cfg["budgets"]}
    for r in range(200):
        idx_all = random_sequences_idx(seqs, r)
        for b in cfg["budgets"]:
            rs[str(b)]["d"].append(crit(idx_all[:b], "d"))
            rs[str(b)]["ds"].append(crit(idx_all[:b], "ds"))
    out["criteria"]["random_200_draws"] = {
        b: {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in c.items()}
        for b, c in rs.items()
    }
    return out


def random_sequences_idx(seqs, r):
    s = dz.random_design(np.random.SeedSequence([12345, r]).generate_state(1)[0], 8)
    return [int(np.flatnonzero((seqs == row).all(axis=1))[0]) for row in s]


def sequences_for(designs, strategy, world, max_cells) -> np.ndarray:
    if strategy == "random":
        seed = np.random.SeedSequence([world["seed"], 1]).generate_state(1)[0]
        return dz.random_design(seed, max_cells)
    return np.asarray(designs["strategies"][strategy]["sequences"])[:max_cells]


# --------------------------------------------------------------------------- campaigns
def jobs(cfg, phase) -> list[tuple]:
    out = []
    for w in worlds(cfg, phase):
        for s in cfg["strategies"]:
            for b in cfg["budgets"]:
                out.append((w["kind"], w["hypothesis"], w["seed"], s, b, cfg["primary_noise"]))
            if phase == "evaluation":
                for lvl in cfg["robustness"]["noise"]:
                    out.append(
                        (w["kind"], w["hypothesis"], w["seed"], s, cfg["robustness"]["budget"], lvl)
                    )
    return out


def job_id(job) -> str:
    kind, hyp, seed, strategy, b, noise = job
    return f"{kind}|{hyp}|{seed}|{strategy}|{b}|{noise}"


def _finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def run_campaign(cfg, designs, job) -> dict:
    kind, hyp, seed, strategy, n_cells, noise_level = job
    t_start = time.time()
    max_cells = cfg["design"]["max_cells"]
    world = g.sample_world(kind, seed, hyp)
    seqs = sequences_for(designs, strategy, world, max_cells)
    sched = g.schedule_from_levels(seqs)
    mult = g.cell_multipliers(seed, max_cells)
    truth = g.simulate(world, sched, mult)
    sd_q, sd_e = cfg["noise"][noise_level]
    s_idx = cfg["strategies"].index(strategy)
    q_obs = np.empty_like(truth["Q"])
    e_obs = np.empty_like(truth["eps"])
    for c in range(max_cells):
        rng = np.random.default_rng([seed, s_idx, NOISE_INDEX[noise_level], c])
        q_obs[c] = truth["Q"][c] + rng.normal(0.0, sd_q, truth["Q"].shape[1])
        e_obs[c] = truth["eps"][c] + rng.normal(0.0, sd_e, truth["eps"].shape[1])
    sched, q_obs, e_obs = sched[:n_cells], q_obs[:n_cells], e_obs[:n_cells]
    noise = inf.estimate_noise(q_obs, e_obs)
    targets = g.target_schedules()
    truth_targets = g.simulate(world, targets)["Q"]
    fit_seed = int(
        np.random.SeedSequence([seed, s_idx, n_cells, NOISE_INDEX[noise_level]]).generate_state(1)[
            0
        ]
    )
    fcfg = cfg["fit"]

    def rmse(pred):
        per = 100.0 * np.sqrt(np.mean((pred - truth_targets) ** 2, axis=1))
        overall = 100.0 * np.sqrt(np.mean((pred - truth_targets) ** 2))
        return [float(v) for v in per], float(overall)

    fits = {}
    for h in HYPOTHESIS_NAMES:
        r = inf.fit_textbook(
            h,
            sched,
            q_obs,
            e_obs,
            noise,
            n_starts=fcfg["textbook_starts"],
            seed=fit_seed,
            max_steps=fcfg["textbook_max_steps"],
            targets=targets,
        )
        se = dict.fromkeys(KINETIC)
        for j, a in enumerate(r["active"]):
            se[PARAM_NAMES[a]] = float(r["se"][j])
        per, overall = rmse(r["target_q"])
        fits[h] = {
            "log_evidence": _finite(r["log_evidence"]),
            "cost": _finite(r["cost"]),
            "misfit": float(r["misfit"]),
            "rss_per_obs": float(r["rss_per_obs"]),
            "theta": {PARAM_NAMES[a]: float(r["theta"][a]) for a in r["active"]},
            "se": {k: v for k, v in se.items() if v is not None},
            "converged": int(np.sum(r["converged"])),
            "steps": r["steps"].tolist(),
            "start_cost_spread": _finite(
                np.max(r["start_costs"][np.isfinite(r["start_costs"])]) - r["cost"]
            )
            if np.isfinite(r["start_costs"]).any()
            else None,
            "rmse_targets": per,
            "rmse": overall,
            "_target_q": r["target_q"],
        }
    post = inf.posterior_probabilities(
        {
            h: f["log_evidence"] if f["log_evidence"] is not None else -np.inf
            for h, f in fits.items()
        }
    )
    bma = sum(post[h] * fits[h]["_target_q"] for h in HYPOTHESIS_NAMES)
    bma_per, bma_overall = rmse(bma)
    for f in fits.values():
        f.pop("_target_q")
    row = {
        "id": job_id(job),
        "kind": kind,
        "hypothesis": hyp,
        "seed": seed,
        "strategy": strategy,
        "budget": n_cells,
        "noise": noise_level,
        "sequences": seqs[:n_cells].tolist(),
        "true": {k: float(world["params"][k]) for k in PARAM_NAMES},
        "true_extra": {k: float(v) for k, v in world["extra"].items()},
        "noise_hat": [float(noise[0]), float(noise[1])],
        "posterior": post,
        "best": max(post, key=post.get),
        "textbook": fits,
        "bma_rmse_targets": bma_per,
        "bma_rmse": bma_overall,
    }
    fit_birn = noise_level == cfg["primary_noise"]
    if fit_birn:
        row["birn"] = {}
        for variant in fcfg["birn_variants"]:
            r = inf.fit_birn(
                sched,
                q_obs,
                e_obs,
                noise,
                n_starts=fcfg["birn_starts"],
                seed=fit_seed,
                variant=variant,
                max_steps=fcfg["birn_max_steps"],
                targets=targets,
            )
            per, overall = rmse(r["target_q"])
            row["birn"][variant] = {
                "cost": _finite(r["cost"]),
                "misfit": float(r["misfit"]),
                "converged": int(np.sum(r["converged"])),
                "steps": r["steps"].tolist(),
                "rmse_targets": per,
                "rmse": overall,
                "describe": birn_describe(r["flat"], variant) if np.isfinite(r["cost"]) else None,
            }
    row["seconds"] = round(time.time() - t_start, 3)
    return row


def done_ids(directory: Path) -> set:
    ids = set()
    for p in directory.glob("results_w*.jsonl"):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    ids.add(json.loads(line)["id"])
    return ids


def read_rows(directory: Path) -> list[dict]:
    rows = []
    for p in sorted(directory.glob("results_w*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def cmd_designs(cfg):
    out = compute_designs(cfg)
    path = design_path(cfg)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({out['information_seconds']} s of information)")


def cmd_run(cfg, phase, worker, n_workers):
    designs = json.loads(design_path(cfg).read_text(encoding="utf-8"))
    directory = out_dir(cfg, phase)
    directory.mkdir(parents=True, exist_ok=True)
    all_jobs = jobs(cfg, phase)
    # assign whole (world, strategy) groups round-robin so that workers get equal budgets
    groups = {}
    for j in all_jobs:
        groups.setdefault((j[2], j[3]), len(groups))
    mine = [j for j in all_jobs if groups[(j[2], j[3])] % n_workers == worker]
    done = done_ids(directory)
    todo = [j for j in mine if job_id(j) not in done]
    print(
        f"{phase}: worker {worker}/{n_workers}: {len(todo)} of {len(mine)} jobs to run", flush=True
    )
    path = directory / f"results_w{worker}.jsonl"
    t0 = time.time()
    for i, job in enumerate(todo):
        try:
            row = run_campaign(cfg, designs, job)
        except Exception as exc:  # record failures instead of stopping the worker
            row = {"id": job_id(job), "failed": repr(exc)}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
    print(f"worker {worker} finished in {time.time() - t0:.0f} s", flush=True)


def cmd_status(cfg, phase):
    directory = out_dir(cfg, phase)
    rows = read_rows(directory) if directory.exists() else []
    n_all = len(jobs(cfg, phase))
    failed = sum(1 for r in rows if "failed" in r)
    print(f"{phase}: {len(rows)}/{n_all} rows, {failed} failed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["designs", "run", "status"])
    ap.add_argument("config")
    ap.add_argument("--phase", choices=["calibration", "evaluation"], default="calibration")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--single-thread", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "designs":
        cmd_designs(cfg)
    elif args.command == "run":
        cmd_run(cfg, args.phase, args.worker, args.workers)
    else:
        cmd_status(cfg, args.phase)


if __name__ == "__main__":
    main()
