"""Phase 5a: trainable tubular (tanks-in-series) reactor networks with variable projection.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase5a_trainable_pfr.json.

Usage (repository root)::

    python benchmarks/synthetic/phase5a_trainable_pfr.py --part run --task delay10 [--resume]
    python benchmarks/synthetic/phase5a_trainable_pfr.py --part run --task narma10 [--resume]
    python benchmarks/synthetic/phase5a_trainable_pfr.py --part summary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase3_comparison as p3  # noqa: E402

from birn import SolverConfig  # noqa: E402
from birn.baselines import lagged_inputs, make_gru  # noqa: E402
from birn.kinetics import inverse_positive, positive  # noqa: E402
from birn.metrics import mse, nrmse  # noqa: E402
from birn.network import TRAINING_SOLVER, count_parameters, log_uniform  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402
from birn.solvers import solve  # noqa: E402
from birn.tasks import delay_task, narma10  # noqa: E402
from birn.training import FitResult, TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase5a"
TAU_FLOOR = 0.05


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ============================================================================ tubular models
def scan_intervals(field, state0, inputs, params, solver):
    ts = jnp.array([0.0, 1.0])

    def body(state, u):
        result = solve(field, state, ts, (params, u), solver)
        state = jnp.where(result.success, result.ys[-1], jnp.nan)
        return state, state

    _, states = jax.lax.scan(body, state0, inputs[:, 0])
    return states


def feed_of(params, u):
    return positive(params["raw_bias"]) + positive(params["raw_gain"]) * u


def make_pfr_line(key, n_tanks: int, solver):
    params = {
        "raw_tau": inverse_positive(log_uniform(key, (n_tanks,), 0.3, 0.45), TAU_FLOOR),
        "raw_gain": inverse_positive(jnp.array(1.0)),
        "raw_bias": inverse_positive(jnp.array(0.1)),
    }

    def field(t, c, packed):
        del t
        p, u = packed
        upstream = jnp.concatenate([jnp.reshape(feed_of(p, u), (1,)), c[:-1]])
        return (upstream - c) / positive(p["raw_tau"], TAU_FLOOR)

    def features(p, inputs):
        return scan_intervals(field, jnp.zeros(n_tanks, dtype=inputs.dtype), inputs, p, solver)

    return params, features, n_tanks


def make_pfr_mixer(key, n_line: int, n_mixers: int, solver):
    k_tau, k_rate = jax.random.split(key)
    centers = np.linspace(1, n_line - 1, n_mixers).round().astype(int)
    logits = np.zeros((n_mixers, n_line))
    logits[np.arange(n_mixers), centers] = 3.0
    params = {
        "raw_tau": inverse_positive(log_uniform(k_tau, (n_line,), 0.65, 0.85), TAU_FLOOR),
        "raw_k": inverse_positive(log_uniform(k_rate, (n_mixers,), 1.0, 5.0)),
        "raw_tau_mixer": inverse_positive(jnp.full(n_mixers, 0.3), TAU_FLOOR),
        "tap_logits": jnp.asarray(logits),
        "raw_gain": inverse_positive(jnp.array(1.0)),
        "raw_bias": inverse_positive(jnp.array(0.1)),
    }

    def field(t, state, packed):
        del t
        p, u = packed
        line, mix = state[:n_line], state[n_line:].reshape(n_mixers, 3)
        feed = feed_of(p, u)
        upstream = jnp.concatenate([jnp.reshape(feed, (1,)), line[:-1]])
        d_line = (upstream - line) / positive(p["raw_tau"], TAU_FLOOR)
        side = jax.nn.softmax(p["tap_logits"], axis=1) @ line
        tau_m = positive(p["raw_tau_mixer"], TAU_FLOOR)
        rate = positive(p["raw_k"]) * mix[:, 0] * mix[:, 1]
        d_mix = jnp.stack(
            [
                (feed - mix[:, 0]) / tau_m - rate,
                (side - mix[:, 1]) / tau_m - rate,
                rate - mix[:, 2] / tau_m,
            ],
            axis=1,
        )
        return jnp.concatenate([d_line, d_mix.reshape(-1)])

    n_states = n_line + 3 * n_mixers

    def features(p, inputs):
        return scan_intervals(field, jnp.zeros(n_states, dtype=inputs.dtype), inputs, p, solver)

    return params, features, n_states


def build(spec: dict, key, solver=None):
    """Return ``(params, features, n_states, is_ode)``; ``features(p, u) -> (T, F)``."""
    solver = TRAINING_SOLVER if solver is None else solver
    if spec["family"] == "pfr_line":
        return (*make_pfr_line(key, spec["n_tanks"], solver), True)
    if spec["family"] == "pfr_mixer":
        return (*make_pfr_mixer(key, spec["n_line"], spec["n_mixers"], solver), True)
    params, features = make_gru(key, 1, 1, spec["hidden"], method="features")
    return params, features, spec["hidden"], False


# ============================================================================ data
def make_data(task_cfg: dict, cfg: dict) -> dict:
    def generate(length, seed):
        if task_cfg["generator"] == "delay":
            return delay_task(length, task_cfg["delay"], seed)
        return narma10(length, seed)

    splits = {
        s: generate(cfg[f"{s}_length"], task_cfg["seeds"][s]) for s in ("train", "val", "test")
    }
    u_tr, y_tr, warm = splits["train"]
    mean, std = float(y_tr[warm:].mean()), float(y_tr[warm:].std())
    starts = np.arange(0, u_tr.shape[0] - cfg["window"] + 1, cfg["window_stride"])
    windows = (
        jnp.asarray(np.stack([u_tr[s : s + cfg["window"]] for s in starts])),
        jnp.asarray(np.stack([(y_tr[s : s + cfg["window"]] - mean) / std for s in starts])),
    )
    arrays = {s: (jnp.asarray(splits[s][0]), jnp.asarray(splits[s][1])) for s in splits}
    return {"arrays": arrays, "scale": (mean, std), "windows": windows, "warmup": warm}


# ============================================================================ training
def train(spec, seed, lr, data, config):
    cfg, tr = config["data"], config["training"]
    lam = config["readout"]["lambda_in_loop"]
    params, feats, n_states, _ = build(spec, jax.random.PRNGKey(seed))
    mean, std = data["scale"]
    u_tr, y_tr = data["arrays"]["train"]
    u_va, y_va = data["arrays"]["val"]
    y_tr_n, y_va_n = (y_tr - mean) / std, (y_va - mean) / std
    wash, eval_wash = cfg["window_washout"], cfg["eval_washout"]

    def loss(p, batch):
        f = jax.vmap(lambda u: feats(p, u))(batch[0])[:, wash:]
        f = f.reshape(-1, f.shape[-1])
        y = batch[1][:, wash:].reshape(-1, 1)
        return mse(y, ridge_predict(ridge_fit(f, y, lam), f))

    def validation(p):
        fitted = ridge_fit(feats(p, u_tr)[eval_wash:], y_tr_n[eval_wash:], lam)
        return nrmse(y_va_n[eval_wash:], ridge_predict(fitted, feats(p, u_va))[eval_wash:])

    result = fit(
        loss,
        params,
        data["windows"],
        TrainingConfig(
            steps=tr["steps"],
            learning_rate=lr,
            batch_size=tr["batch_size"],
            eval_every=tr["eval_every"],
            clip_norm=tr["clip_norm"],
            weight_decay=tr["weight_decay"],
            seed=seed,
        ),
        validation_fn=validation,
    )
    return result, n_states, count_parameters(params) + n_states + 1  # readout included


def evaluate(spec, result, data, config) -> dict:
    eval_wash = config["data"]["eval_washout"]
    _, feats, _, is_ode = build(spec, jax.random.PRNGKey(0))
    feats = jax.jit(feats)
    f = {s: feats(result.params, data["arrays"][s][0])[eval_wash:] for s in data["arrays"]}
    y = {s: data["arrays"][s][1][eval_wash:] for s in data["arrays"]}
    best = None
    for lam in config["readout"]["final_lambda_grid"]:
        fitted = ridge_fit(f["train"], y["train"], lam)
        val = float(mse(y["val"], ridge_predict(fitted, f["val"])))
        if best is None or val < best[0]:
            best = (val, lam, fitted)
    _, lam, fitted = best
    prediction = ridge_predict(fitted, f["test"])
    test = {"nrmse": float(nrmse(y["test"], prediction)), "lambda": lam}
    if is_ode:
        c = config["check_solver"]
        tight = SolverConfig(
            c["method"], rtol=c["rtol"], atol=c["atol"], max_steps=c["max_steps"], throw=False
        )
        _, tight_feats, _, _ = build(spec, jax.random.PRNGKey(0), tight)
        tight_pred = ridge_predict(
            fitted, jax.jit(tight_feats)(result.params, data["arrays"]["test"][0])[eval_wash:]
        )
        test["solver_check_nrmse"] = float(nrmse(y["test"], tight_pred))
        test["solver_check_max_abs_output_diff"] = float(jnp.max(jnp.abs(tight_pred - prediction)))
        if "raw_tau" in result.params:
            tau = np.asarray(positive(result.params["raw_tau"], TAU_FLOOR))
            test["line_residence_time"] = {
                "total": float(tau.sum()),
                "min": float(tau.min()),
                "max": float(tau.max()),
            }
    return test


def run(task: str, config: dict, resume: bool) -> None:
    data = make_data(config["data"]["tasks"][task], config["data"])
    path = OUT / f"results_{task}.json"
    if path.exists() and not resume:
        path.unlink()
    existing = json.loads(path.read_text()) if path.exists() else []

    def append(row):
        rows = json.loads(path.read_text()) if path.exists() else []
        path.write_text(json.dumps([*rows, row], indent=1, default=float) + "\n")

    if p3.find_row(existing, kind="reference", model="lags32") is None:
        eval_wash = config["data"]["eval_washout"]
        lags = {
            s: jnp.asarray(lagged_inputs(np.asarray(data["arrays"][s][0]), 32))[eval_wash:]
            for s in data["arrays"]
        }
        fitted = ridge_fit(lags["train"], data["arrays"]["train"][1][eval_wash:], 1e-5)
        value = float(
            nrmse(data["arrays"]["test"][1][eval_wash:], ridge_predict(fitted, lags["test"]))
        )
        append({"task": task, "model": "lags32", "kind": "reference", "test": {"nrmse": value}})
        log(f"{task} reference lags32: {value:.4f}")
    for name, spec in config["models"].items():
        grid = {}
        for lr in config["learning_rate_grid"]:
            row = p3.find_row(existing, kind="lr_selection", model=name, learning_rate=lr)
            file = OUT / "params" / f"{task}_{name}_lr{lr}.npz"
            if row is not None and file.exists():
                template = build(spec, jax.random.PRNGKey(0))[0]
                result = FitResult(
                    p3.load_params(file, template),
                    row["best_step"],
                    row["best_validation"],
                    {},
                    row["failed"],
                    row["wall_time_s"],
                    row["compile_time_s"],
                )
                grid[lr] = (result, row["n_states"], row["n_params"])
                continue
            result, n_states, n_params = train(spec, 0, lr, data, config)
            grid[lr] = (result, n_states, n_params)
            p3.save_params(file, result.params)
            append(p3.record("lr_selection", task, name, 0, lr, result, n_states, n_params))
            val, step = result.best_validation, result.best_step
            log(
                f"{task} {name} seed0 lr={lr}: val={val:.4g} step={step} t={result.wall_time_s:.0f}s"  # noqa: E501
            )
        finite = {lr: r for lr, r in grid.items() if np.isfinite(r[0].best_validation)}
        if not finite:
            log(f"{task} {name}: every learning rate failed")
            continue
        best_lr = min(finite, key=lambda lr: finite[lr][0].best_validation)
        for seed in config["seeds"]:
            if p3.find_row(existing, kind="final", model=name, seed=seed) is not None:
                continue
            result, n_states, n_params = (
                grid[best_lr] if seed == 0 else train(spec, seed, best_lr, data, config)
            )
            test = evaluate(spec, result, data, config)
            append(p3.record("final", task, name, seed, best_lr, result, n_states, n_params, test))
            log(f"{task} {name} seed{seed} lr={best_lr}: test={test} t={result.wall_time_s:.0f}s")


def summarize(config: dict) -> dict:
    summary = {}
    for task in config["data"]["tasks"]:
        path = OUT / f"results_{task}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        stats = {}
        for name in config["models"]:
            finals = [r for r in rows if r["kind"] == "final" and r["model"] == name]
            if not finals:
                continue
            values = [r["test"]["nrmse"] for r in finals]
            stats[name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "n": len(values),
                "n_params": finals[0]["n_params"],
                "learning_rate": finals[0]["learning_rate"],
                "mean_time_s": float(np.mean([r["wall_time_s"] for r in finals])),
                "failed": int(sum(r["failed"] for r in finals)),
            }
        comparisons = {}
        for a in (m for m in stats if m.startswith("pfr")):
            for b in (m for m in stats if m.startswith("gru")):
                diff = stats[b]["mean"] - stats[a]["mean"]
                margin = stats[a]["sd"] + stats[b]["sd"]
                comparisons[f"{a} vs {b}"] = {
                    "improvement": diff,
                    "margin": margin,
                    "verdict": "clearly better"
                    if diff > margin
                    else ("clearly worse" if diff < -margin else "not distinguishable"),
                }
        reference = next((r["test"]["nrmse"] for r in rows if r["kind"] == "reference"), None)
        summary[task] = {"models": stats, "comparisons": comparisons, "lags32": reference}
    return summary


def make_figure(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    zoo_path = REPO / "artifacts" / "explore_reactor_zoo" / "summary.json"
    zoo = json.loads(zoo_path.read_text())["summary"] if zoo_path.exists() else {}
    titles = {
        "delay10": "Delay-10 — test NRMSE (lower is better)",
        "narma10": "NARMA-10 — test NRMSE (lower is better)",
    }
    fig, axes = plt.subplots(1, len(summary), figsize=(6.5 * len(summary), 4.8), dpi=150)
    for ax, (task, entry) in zip(np.atleast_1d(axes), summary.items(), strict=True):
        bars = [
            (
                name,
                s["mean"],
                s["sd"],
                "#257de0" if name.startswith("pfr") else "#00b894",
                f"{s['n_params']} p",
            )
            for name, s in entry["models"].items()
        ]
        for family, label in (
            ("pfr_inert", "pfr_line, not trained"),
            ("esn", "ESN-32, not trained"),
        ):
            if family in zoo.get(task, {}):
                bars.append(
                    (
                        label,
                        zoo[task][family]["mean"],
                        zoo[task][family]["sd"],
                        "#9ec5f0" if "pfr" in family else "#a8e6d5",
                        "",
                    )
                )
        if entry["lags32"] is not None:
            bars.append(("last 32 inputs (linear)", entry["lags32"], 0.0, "#666666", ""))
        bars.sort(key=lambda b: b[1])
        for y, (_, mean, sd, color, note) in enumerate(bars):
            ax.barh(
                y,
                mean,
                xerr=sd if sd else None,
                color=color,
                height=0.62,
                error_kw={"elinewidth": 1, "ecolor": "#191919"},
            )
            ax.text(
                mean + sd,
                y,
                f"  {mean:.3f} {('(' + note + ')') if note else ''}",
                va="center",
                fontsize=7,
            )
        ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(b[1] + b[2] for b in bars) * 1.25)
        ax.set_title(titles.get(task, task), loc="left", fontsize=10, color="#191919")
        ax.grid(True, axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for lab, c in (
            ("tubular reactors, trained", "#257de0"),
            ("GRU, trained", "#00b894"),
            ("not trained (reservoirs)", "#9ec5f0"),
            ("linear reference", "#666666"),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        "phase5a-trainable-pfr-v1 — variable projection for all trained models "
        "(mean ± SD, 3 seeds; p = parameters)",
        x=0.01,
        ha="left",
        fontsize=10,
        color="#191919",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["run", "summary"], required=True)
    parser.add_argument("--task", choices=["delay10", "narma10"])
    parser.add_argument("--config", default=str(REPO / "configs" / "phase5a_trainable_pfr.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize(config)
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(summary, OUT / "phase5a_trainable_pfr.png")
        log(json.dumps(summary, indent=1))
        return
    metadata = run_metadata(REPO)
    suffix = "_resume" if args.resume else ""
    write_manifest(OUT / f"manifest_{args.task}{suffix}.json", metadata=metadata, config=config)
    sha, dirty = metadata["git"]["sha"][:10], metadata["git"]["dirty"]
    log(f"start {args.task} at git {sha} dirty={dirty} resume={args.resume}")
    run(args.task, config, args.resume)
    log(f"done {args.task}")


if __name__ == "__main__":
    main()
