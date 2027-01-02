"""BIRN-Plant experiments: one resumable runner for the frozen plant configurations.

Protocol: docs/PLANT_PROTOCOL.md. Every model is a feature generator followed by the shared
closed-form ridge readout (``birn.readout``); trainable models are trained by variable
projection with the procedure of ``phase5a-trainable-pfr-v1``.

Usage (repository root)::

    python benchmarks/plant/run.py --config configs/plant/phase2_memory.json --part run [--resume]
    python benchmarks/plant/run.py --config configs/plant/phase2_memory.json --part summary

``--calibration`` replaces the data seeds by the calibration seeds of the configuration,
never evaluates the test split and writes to a separate folder (timing and crash checks).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmarks" / "synthetic"))
import phase3_comparison as p3  # noqa: E402
import phase3b_quickfix as p3b  # noqa: E402

from birn import SolverConfig  # noqa: E402
from birn.baselines import (  # noqa: E402
    esn_features,
    lag_product_features,
    make_gru,
    make_linear_ssm,
    make_mlp_features,
)
from birn.metrics import mse, nrmse  # noqa: E402
from birn.network import TRAINING_SOLVER, count_parameters  # noqa: E402
from birn.plant import (  # noqa: E402
    delay_line,
    make_cascade,
    make_delay_bank,
    make_gamma_memory,
    make_hybrid,
    make_linear_plant,
    make_tank_bank,
    make_tapped_delay,
)
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402
from birn.tasks import delayed_product, multi_delay_task, narma10  # noqa: E402
from birn.training import FitResult, TrainingConfig, fit  # noqa: E402

SOLVED = ("hybrid_kinetic", "birn")
START = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ============================================================================ configuration
def expand_models(config: dict) -> dict:
    """Explicit models plus one copy of every template per state budget (``<name>_k<K>``)."""
    models = dict(config.get("models", {}))
    for name, template in config.get("model_templates", {}).items():
        for k in config["state_budgets"]:
            models[f"{name}_k{k}"] = {**template, "k": k}
    return models


def family_key(spec: dict) -> str:
    if spec["family"] == "hybrid":
        return f"hybrid_{spec['kind']}"
    return spec["family"]


# ============================================================================ models
def build(spec: dict, seed: int, config: dict, solver=None) -> dict:
    """Return a dict with ``params``, ``features(p, u) -> (T, F)``, counts and flags.

    ``features`` takes the input sequence of shape ``(T, 1)``. ``jit`` is False for the
    NumPy feature generators of the fixed controls.
    """
    key = jax.random.PRNGKey(seed)
    family = spec["family"]
    max_delay = config.get("max_delay", 30)
    k = spec.get("k")
    model = {"jit": True, "describe": lambda params: {}}
    if family == "tapped_delay":
        params, feats, info, describe = make_tapped_delay(k)
    elif family == "delay":
        params, feats, info, describe = make_delay_bank(k, max_delay, spec["trainable"])
    elif family == "bank":
        params, feats, info, describe = make_tank_bank(
            key, k, spec["trainable"], init=spec.get("init", "logspaced")
        )
    elif family == "cascade":
        params, feats, info, describe = make_cascade(k, spec["mode"])
    elif family == "gamma":
        params, feats, info, describe = make_gamma_memory(k, spec["trainable"], spec.get("mu", 0.5))
    elif family == "linear_plant":
        params, feats, info, describe = make_linear_plant(
            key, spec["n_taps"], spec["n_tanks"], spec["n_stages"], max_delay
        )
    elif family == "hybrid":
        unit_solver = None
        if spec["kind"] == "kinetic":
            unit_solver = TRAINING_SOLVER if solver is None else solver
        params, feats, info, describe = make_hybrid(
            key,
            spec["n_taps"],
            spec["n_tanks"],
            spec["n_units"],
            max_delay,
            spec["kind"],
            unit_solver,
        )
    else:
        info = describe = None
        if family == "ssm":
            params, feats = make_linear_ssm(key, k, spec["kind"])
            counts = (k, k, 0)
        elif family == "gru":
            hidden = spec.get("hidden", k)
            params, feats = make_gru(key, 1, 1, hidden, method="features")
            counts = (hidden, hidden, 0)
        elif family == "esn":
            units = spec.get("units", k)
            params, counts, model["jit"] = {}, (units, units, 0), False

            def feats(p, u, units=units):
                return jnp.asarray(esn_features(seed, np.asarray(u), n_units=units))

        elif family == "lag_product":
            lags = spec["lags"]
            params, model["jit"] = {}, False
            counts = (lags + lags * (lags + 1) // 2, 0, lags)

            def feats(p, u, lags=lags):
                return jnp.asarray(lag_product_features(np.asarray(u), lags))

        elif family == "delay_mlp":
            lags, width = spec["lags"], spec["width"]
            params, hidden_fn = make_mlp_features(key, lags, width)
            counts = (width, 0, lags)
            taps = jnp.arange(lags, dtype=float)

            def feats(p, u):
                window = delay_line(u[:, 0], taps, lags - 1)[0]
                return jax.vmap(lambda row: hidden_fn(p, row))(window)

        elif family == "birn":
            birn_config = json.loads((REPO / spec["reference_config"]).read_text())
            reactor = p3b.make_model("sequence", spec, birn_config, 1, solver)
            params = reactor.init(key)
            feats = p3b.feature_fn("sequence", reactor)
            n = reactor.network.n_compartments * reactor.network.n_species
            counts = (n, n, 0)
        else:
            raise ValueError(f"unknown family {family!r}")
    if info is not None:
        counts = tuple(info)
        model["describe"] = describe
    model.update(
        params=params,
        features=feats,
        n_features=counts[0],
        n_latent_states=counts[1],
        n_buffer_samples=counts[2],
        n_nonlinear_params=count_parameters(params) if params else 0,
        trainable=bool(params),
        stochastic=family in ("esn", "ssm", "gru", "delay_mlp", "linear_plant", "hybrid", "birn")
        or spec.get("init") == "random",
        solved=family_key(spec) in SOLVED,
    )
    return model


# ============================================================================ data
def generate(task_cfg: dict, length: int, seed: int):
    kind = task_cfg["generator"]
    if kind == "multi_delay":
        return multi_delay_task(length, tuple(task_cfg["delays"]), seed)
    if kind == "delayed_product":
        return delayed_product(length, task_cfg["delay"], seed)
    if kind == "narma10":
        return narma10(length, seed)
    raise ValueError(f"unknown generator {kind!r}")


def make_data(task_cfg: dict, cfg: dict, calibration: bool) -> dict:
    seeds = task_cfg["calibration_seeds" if calibration else "seeds"]
    splits = {s: generate(task_cfg, cfg[f"{s}_length"], seeds[s]) for s in ("train", "val", "test")}
    u_tr, y_tr, warm = splits["train"]
    mean, std = y_tr[warm:].mean(axis=0), y_tr[warm:].std(axis=0)
    starts = np.arange(0, u_tr.shape[0] - cfg["window"] + 1, cfg["window_stride"])
    windows = (
        jnp.asarray(np.stack([u_tr[s : s + cfg["window"]] for s in starts])),
        jnp.asarray(np.stack([(y_tr[s : s + cfg["window"]] - mean) / std for s in starts])),
    )
    arrays = {s: (jnp.asarray(splits[s][0]), jnp.asarray(splits[s][1])) for s in splits}
    return {"arrays": arrays, "scale": (jnp.asarray(mean), jnp.asarray(std)), "windows": windows}


# ============================================================================ training
def train(spec: dict, seed: int, lr: float, data: dict, config: dict) -> FitResult:
    cfg, tr = config["data"], config["training"]
    lam = config["readout"]["lambda_in_loop"]
    model = build(spec, seed, config)
    feats = model["features"]
    mean, std = data["scale"]
    u_tr, y_tr = data["arrays"]["train"]
    u_va, y_va = data["arrays"]["val"]
    y_tr_n, y_va_n = (y_tr - mean) / std, (y_va - mean) / std
    wash, eval_wash = cfg["window_washout"], cfg["eval_washout"]

    def loss(p, batch):
        f = jax.vmap(lambda u: feats(p, u))(batch[0])[:, wash:]
        f = f.reshape(-1, f.shape[-1])
        y = batch[1][:, wash:].reshape(f.shape[0], -1)
        return mse(y, ridge_predict(ridge_fit(f, y, lam), f))

    def validation(p):
        fitted = ridge_fit(feats(p, u_tr)[eval_wash:], y_tr_n[eval_wash:], lam)
        return nrmse(y_va_n[eval_wash:], ridge_predict(fitted, feats(p, u_va))[eval_wash:])

    return fit(
        loss,
        model["params"],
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


def column_scores(y_true, y_pred) -> tuple[list[float], list[float]]:
    """Per-output NRMSE and squared correlation."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores, correlations = [], []
    for c in range(y_true.shape[1]):
        scores.append(float(nrmse(y_true[:, c], y_pred[:, c])))
        if np.std(y_pred[:, c]) > 0:
            correlations.append(float(np.corrcoef(y_true[:, c], y_pred[:, c])[0, 1] ** 2))
        else:
            correlations.append(0.0)
    return scores, correlations


def evaluate(spec: dict, seed: int, params, data: dict, config: dict, calibration: bool) -> dict:
    """Fit the readout on train, choose the penalty on validation, score once on test."""
    eval_wash = config["data"]["eval_washout"]
    model = build(spec, seed, config)
    feats = jax.jit(model["features"]) if model["jit"] else model["features"]
    splits = ("train", "val") if calibration else ("train", "val", "test")
    f = {s: feats(params, data["arrays"][s][0])[eval_wash:] for s in splits}
    y = {s: data["arrays"][s][1][eval_wash:] for s in splits}
    best = None
    for lam in config["readout"]["final_lambda_grid"]:
        fitted = ridge_fit(f["train"], y["train"], lam)
        val = float(mse(y["val"], ridge_predict(fitted, f["val"])))
        if best is None or val < best[0]:
            best = (val, lam, fitted)
    _, lam, fitted = best
    val_scores, _ = column_scores(y["val"], ridge_predict(fitted, f["val"]))
    out = {
        "lambda": lam,
        "val_nrmse": float(np.mean(val_scores)),
        "val_nrmse_per_output": val_scores,
    }

    z = np.asarray(f["train"])
    z = (z - z.mean(axis=0)) / np.sqrt(z.var(axis=0) + 1e-12)
    singular = np.linalg.svd(z, compute_uv=False)
    out["feature_condition_number"] = float(singular[0] / max(singular[-1], 1e-300))
    out["feature_numerical_rank"] = int(np.sum(singular > 1e-8 * singular[0]))
    out["parameters"] = model["describe"](params)
    out["nonfinite_features"] = bool(
        any(not np.all(np.isfinite(np.asarray(v))) for v in f.values())
    )
    if calibration:
        return out

    prediction = ridge_predict(fitted, f["test"])
    scores, correlations = column_scores(y["test"], prediction)
    out.update(
        nrmse=float(np.mean(scores)),
        nrmse_per_output=scores,
        squared_correlation_per_output=correlations,
        memory_capacity=float(np.sum(correlations)),
    )
    u_test = data["arrays"]["test"][0]
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        jax.block_until_ready(feats(params, u_test))
        timings.append(time.perf_counter() - t0)
    out["inference_s"] = statistics.median(timings)
    if model["solved"]:
        c = config["check_solver"]
        tight = SolverConfig(
            c["method"], rtol=c["rtol"], atol=c["atol"], max_steps=c["max_steps"], throw=False
        )
        tight_feats = jax.jit(build(spec, seed, config, tight)["features"])
        tight_pred = ridge_predict(fitted, tight_feats(params, u_test)[eval_wash:])
        out["solver_check_nrmse"] = float(np.mean(column_scores(y["test"], tight_pred)[0]))
        out["solver_check_max_abs_output_diff"] = float(jnp.max(jnp.abs(tight_pred - prediction)))
    return out


# ============================================================================ run
def base_row(kind, task, name, seed, lr, model, n_outputs) -> dict:
    return {
        "task": task,
        "model": name,
        "kind": kind,
        "seed": seed,
        "learning_rate": lr,
        "n_features": model["n_features"],
        "n_latent_states": model["n_latent_states"],
        "n_buffer_samples": model["n_buffer_samples"],
        "n_nonlinear_params": model["n_nonlinear_params"],
        "n_readout_params": (model["n_features"] + 1) * n_outputs,
    }


def fit_fields(result: FitResult) -> dict:
    return {
        "best_validation": result.best_validation,
        "best_step": result.best_step,
        "failed": result.failed,
        "wall_time_s": result.wall_time_s,
        "compile_time_s": result.compile_time_s,
    }


def run(
    config: dict,
    out: Path,
    resume: bool,
    calibration: bool,
    only_task: str | None,
    only_models: list[str] | None,
) -> None:
    models = expand_models(config)
    if only_models is not None:
        models = {name: spec for name, spec in models.items() if name in only_models}
    budget = config["budget"]["wall_seconds"]
    for task, task_cfg in config["data"]["tasks"].items():
        if only_task is not None and task != only_task:
            continue
        data = make_data(task_cfg, config["data"], calibration)
        n_outputs = data["arrays"]["train"][1].shape[1]
        path = out / f"results_{task}.json"
        if path.exists() and not resume:
            path.unlink()

        def rows(path=path):
            return json.loads(path.read_text()) if path.exists() else []

        def append(row, path=path, rows=rows):
            row["elapsed_s"] = time.perf_counter() - START
            path.write_text(json.dumps([*rows(), row], indent=1, default=float) + "\n")

        for name, spec in models.items():
            if "tasks" in spec and task not in spec["tasks"]:
                continue
            if time.perf_counter() - START > budget:
                log(f"budget of {budget} s exhausted before {task}/{name}; stopping")
                return
            probe = build(spec, 0, config)
            seeds = config["seeds"] if probe["stochastic"] or probe["trainable"] else [None]
            if calibration:
                seeds = seeds[:1]
            if not probe["trainable"]:
                for seed in seeds:
                    if p3.find_row(rows(), kind="final", model=name, seed=seed) is not None:
                        continue
                    model = build(spec, seed or 0, config)
                    test = evaluate(spec, seed or 0, {}, data, config, calibration)
                    append(
                        {
                            **base_row("final", task, name, seed, None, model, n_outputs),
                            "training": "readout_only",
                            "test": test,
                        }
                    )
                    log(f"{task} {name} seed{seed}: {test.get('nrmse', test['val_nrmse']):.4f}")
                continue

            grid = {}
            selection_seed = config["lr_selection_seed"]
            lr_grid = (
                [spec["learning_rate"]] if "learning_rate" in spec else config["learning_rate_grid"]
            )
            if calibration:  # timing and crash check only: one learning rate, one seed
                lr_grid = lr_grid[len(lr_grid) // 2 :][:1]
                seeds = [selection_seed]
            if len(lr_grid) > 1:
                for lr in lr_grid:
                    row = p3.find_row(rows(), kind="lr_selection", model=name, learning_rate=lr)
                    file = out / "params" / f"{task}_{name}_lr{lr}.npz"
                    if row is not None and file.exists():
                        grid[lr] = FitResult(
                            p3.load_params(file, probe["params"]),
                            row["best_step"],
                            row["best_validation"],
                            {},
                            row["failed"],
                            row["wall_time_s"],
                            row["compile_time_s"],
                        )
                        continue
                    result = train(spec, selection_seed, lr, data, config)
                    grid[lr] = result
                    p3.save_params(file, result.params)
                    append(
                        {
                            **base_row(
                                "lr_selection", task, name, selection_seed, lr, probe, n_outputs
                            ),
                            **fit_fields(result),
                        }
                    )
                    log(
                        f"{task} {name} lr={lr}: val={result.best_validation:.4g} "
                        f"step={result.best_step} t={result.wall_time_s:.0f}s"
                    )
                finite = {lr: r for lr, r in grid.items() if np.isfinite(r.best_validation)}
                if not finite:
                    log(f"{task} {name}: every learning rate failed")
                    append(
                        {
                            **base_row(
                                "failed", task, name, selection_seed, None, probe, n_outputs
                            ),
                            "reason": "every learning rate failed",
                        }
                    )
                    continue
                best_lr = min(finite, key=lambda lr: finite[lr].best_validation)
            else:
                best_lr = lr_grid[0]
            for seed in seeds:
                if p3.find_row(rows(), kind="final", model=name, seed=seed) is not None:
                    continue
                if time.perf_counter() - START > budget:
                    log(f"budget of {budget} s exhausted during {task}/{name}; stopping")
                    return
                reuse = seed == selection_seed and best_lr in grid
                result = grid[best_lr] if reuse else train(spec, seed, best_lr, data, config)
                model = build(spec, seed, config)
                row = {
                    **base_row("final", task, name, seed, best_lr, model, n_outputs),
                    "training": "variable_projection",
                    **fit_fields(result),
                }
                if np.isfinite(result.best_validation):
                    row["test"] = evaluate(spec, seed, result.params, data, config, calibration)
                    shown = row["test"].get("nrmse", row["test"]["val_nrmse"])
                else:
                    shown = float("nan")
                append(row)
                log(
                    f"{task} {name} seed{seed} lr={best_lr}: {shown:.4f} "
                    f"t={result.wall_time_s:.0f}s"
                )
        write_manifest(
            out / f"manifest_{task}.json",
            metadata=run_metadata(REPO),
            config=config,
            calibration=calibration,
            wall_seconds_this_process=time.perf_counter() - START,
        )


# ============================================================================ summary
def aggregate(out: Path, config: dict) -> dict:
    summary = {}
    for task in config["data"]["tasks"]:
        path = out / f"results_{task}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        table = {}
        for name in expand_models(config):
            finals = [r for r in rows if r["model"] == name and r["kind"] == "final"]
            if not finals:
                continue
            scored = [r for r in finals if "test" in r and "nrmse" in r["test"]]
            values = np.array([r["test"]["nrmse"] for r in scored])
            per_output = np.array([r["test"]["nrmse_per_output"] for r in scored])
            entry = {
                "n_runs": len(finals),
                "n_failed": len(finals) - len(scored),
                "seeds": [r["seed"] for r in scored],
                "values": values.tolist(),
                "mean": float(values.mean()) if len(values) else None,
                "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "per_output_mean": per_output.mean(axis=0).tolist() if len(values) else None,
                "memory_capacity": float(np.mean([r["test"]["memory_capacity"] for r in scored]))
                if scored
                else None,
                "training": finals[0]["training"],
                "learning_rate": finals[0]["learning_rate"],
            }
            for field in (
                "n_features",
                "n_latent_states",
                "n_buffer_samples",
                "n_nonlinear_params",
                "n_readout_params",
            ):
                entry[field] = finals[0][field]
            walls = [r["wall_time_s"] for r in finals if "wall_time_s" in r]
            entry["train_wall_s"] = float(np.mean(walls)) if walls else 0.0
            entry["inference_s"] = (
                float(np.mean([r["test"]["inference_s"] for r in scored])) if scored else None
            )
            entry["feature_numerical_rank"] = (
                float(np.mean([r["test"]["feature_numerical_rank"] for r in scored]))
                if scored
                else None
            )
            checks = [
                r["test"]["solver_check_max_abs_output_diff"]
                for r in scored
                if "solver_check_max_abs_output_diff" in r["test"]
            ]
            if checks:
                entry["solver_check_max_abs_output_diff"] = float(max(checks))
            table[name] = entry
        summary[task] = table
    return summary


def decide(summary: dict, config: dict) -> dict:
    """Apply the pre-registered decision rule of the configuration (Phase 3)."""
    rule = config.get("decision_rule")
    if rule is None:
        return {}
    decisions = {}
    for task, table in summary.items():
        candidate = table.get(rule["candidate"])
        controls = {n: table[n] for n in rule["controls"] if n in table and table[n]["mean"]}
        if candidate is None or candidate["mean"] is None or not controls:
            decisions[task] = {"status": "incomplete"}
            continue
        strongest = min(controls, key=lambda n: controls[n]["mean"])
        ratio = candidate["mean"] / controls[strongest]["mean"]
        paired = None
        if candidate["seeds"] == controls[strongest]["seeds"]:
            paired = int(
                np.sum(np.array(candidate["values"]) < np.array(controls[strongest]["values"]))
            )
        elif len(controls[strongest]["values"]) == 1:
            paired = int(np.sum(np.array(candidate["values"]) < controls[strongest]["values"][0]))
        accuracy = ratio <= 1.0 - rule["relative_improvement"] and paired == len(
            candidate["values"]
        )
        time_ratio = None
        if controls[strongest]["train_wall_s"] > 0:
            time_ratio = candidate["train_wall_s"] / controls[strongest]["train_wall_s"]
        comparable = ratio <= 1.0 + rule["comparable_margin"]
        cheaper = time_ratio is not None and time_ratio <= rule["cheaper_time_ratio"]
        decisions[task] = {
            "candidate": rule["candidate"],
            "strongest_control": strongest,
            "candidate_mean": candidate["mean"],
            "control_mean": controls[strongest]["mean"],
            "error_ratio": ratio,
            "seeds_where_candidate_is_better": paired,
            "training_time_ratio": time_ratio,
            "supported_by_accuracy": bool(accuracy),
            "supported_by_cost": bool(comparable and cheaper),
            "supported": bool(accuracy or (comparable and cheaper)),
        }
    return decisions


def print_tables(summary: dict, decisions: dict) -> None:
    for task, table in summary.items():
        print(f"\n== {task} ==")
        print(
            f"{'model':<28}{'NRMSE':>9}{'SD':>8}{'runs':>5}{'feat':>6}{'state':>6}{'buf':>5}"
            f"{'nonlin':>7}{'train s':>9}{'rank':>6}"
        )
        for name, e in sorted(table.items(), key=lambda kv: kv[1]["mean"] or 9):
            mean = "failed" if e["mean"] is None else f"{e['mean']:.4f}"
            print(
                f"{name:<28}{mean:>9}{e['sd']:>8.4f}{e['n_runs']:>5}{e['n_features']:>6}"
                f"{e['n_latent_states']:>6}{e['n_buffer_samples']:>5}"
                f"{e['n_nonlinear_params']:>7}{e['train_wall_s']:>9.1f}"
                f"{(e['feature_numerical_rank'] or 0):>6.0f}"
            )
        if task in decisions:
            print("decision:", json.dumps(decisions[task], default=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", choices=["run", "summary"], required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--task", default=None)
    parser.add_argument("--models", default=None, help="comma-separated subset of model names")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    name = config["experiment_id"] + ("_calibration" if args.calibration else "")
    out = REPO / "artifacts" / "plant" / name
    out.mkdir(parents=True, exist_ok=True)
    if args.part == "run":
        only = args.models.split(",") if args.models else None
        run(config, out, args.resume, args.calibration, args.task, only)
        return
    summary = aggregate(out, config)
    decisions = decide(summary, config)
    write_manifest(
        out / "summary.json",
        metadata=run_metadata(REPO),
        config=config,
        summary=summary,
        decisions=decisions,
    )
    print_tables(summary, decisions)
    import figures

    figures.make(config, summary, out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
