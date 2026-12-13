"""Phase 4a: go/no-go for BIRN-Physics on synthetic lithium-metal CE forecasting.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase4a_physics_gonogo.json.

Usage (repository root)::

    python benchmarks/batteries/phase4a_physics_gonogo.py --part run [--resume]
    python benchmarks/batteries/phase4a_physics_gonogo.py --part summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from birn import SolverConfig  # noqa: E402
from birn.baselines import make_gru_forecaster  # noqa: E402
from birn.physics import LI_METAL_SPECIES, LiMetalCycleModel  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.synthetic_li_metal import LiMetalMechanism, simulate_cells  # noqa: E402
from birn.training import TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase4a"
MODELS = ("birn_physics", "gru", "ridge", "train_mean_same_current", "persistence")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def append(path: Path, row: dict) -> None:
    rows = json.loads(path.read_text()) if path.exists() else []
    rows.append(row)
    path.write_text(json.dumps(rows, indent=1, default=float) + "\n")


# ============================================================================ data
def make_cells(currents, n_cycles: int, seed: int) -> dict:
    data = simulate_cells(LiMetalMechanism(), currents, n_cycles, seed)
    return {
        "j": data.current,
        "y": 100.0 * (1.0 - data.ce),  # inefficiency, percentage points
        "sei": data.sei,
        "dead": data.dead,
        "electrolyte": data.electrolyte,
    }


def cycled(values, n: int) -> list[float]:
    return [values[i % len(values)] for i in range(n)]


def make_split(config: dict, n_train: int, replicate: int) -> dict:
    d = config["data"]
    offset = 100 * replicate + n_train
    n_val = max(2, n_train // 2)
    return {
        "train": make_cells(
            cycled(d["train_currents"], n_train), d["n_cycles"], d["seeds"]["train"] + offset
        ),
        "val": make_cells(
            cycled(d["train_currents"], n_val), d["n_cycles"], d["seeds"]["val"] + offset
        ),
        "test_in": make_cells(
            cycled(d["train_currents"], d["n_test"]), d["n_cycles"], d["seeds"]["test_in"]
        ),
        "test_extrap": make_cells(
            [d["extrapolation_current"]] * d["n_test"], d["n_cycles"], d["seeds"]["test_extrap"]
        ),
    }


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> dict:
    """Macro (per-cell) RMSE/MAE over the forecast cycles; arrays are (cells, cycles)."""
    err = np.asarray(y_pred)[:, k:] - np.asarray(y_true)[:, k:]

    def macro_rmse(e):
        return float(np.mean(np.sqrt(np.mean(e**2, axis=1))))

    return {
        "rmse": macro_rmse(err),
        "mae": float(np.mean(np.abs(err))),
        "rmse_early": macro_rmse(err[:, : 50 - k]),
        "rmse_late": macro_rmse(err[:, 50 - k :]),
    }


# ============================================================================ BIRN-Physics
def physics_functions(model: LiMetalCycleModel, config: dict):
    cfg = config["physics"]
    n_cycles, k = config["data"]["n_cycles"], config["data"]["observed_cycles"]
    prior = cfg["latent_prior"]

    def predict(theta, z, j, n):
        return 100.0 * (1.0 - model.simulate(theta, z, j, n)[0])

    def train_loss(params, batch):
        index, j, y = batch
        pred = jax.vmap(lambda z, jj: predict(params["theta"], z, jj, n_cycles))(
            params["z"][index], j
        )
        return jnp.mean((pred - y) ** 2) + prior * jnp.mean(params["z"][index] ** 2)

    inner_opt = optax.adam(cfg["inner_learning_rate"])

    def fit_latent(theta, j, y_observed):
        """Per-cell latent from the first K cycles only (held-out cells)."""

        def loss(z):
            return jnp.mean((predict(theta, z, j, k) - y_observed) ** 2) + prior * jnp.mean(z**2)

        def step(carry, _):
            z, state = carry
            grad = jax.grad(loss)(z)
            updates, state = inner_opt.update(grad, state)
            return (z + updates, state), None

        z0 = jnp.zeros(2)
        (z, _), _ = jax.lax.scan(step, (z0, inner_opt.init(z0)), None, length=cfg["inner_steps"])
        return z

    @jax.jit
    def forecast(theta, j, y):
        z = jax.vmap(lambda jj, yy: fit_latent(theta, jj, yy[:k]))(j, y)
        return jax.vmap(lambda zz, jj: predict(theta, zz, jj, n_cycles))(z, j), z

    return train_loss, forecast


def run_physics(split, config, seed) -> dict:
    cfg = config["physics"]
    k = config["data"]["observed_cycles"]
    model = LiMetalCycleModel()
    train_loss, forecast = physics_functions(model, config)
    tr, va = split["train"], split["val"]
    n = len(tr["j"])
    data = (jnp.arange(n), jnp.asarray(tr["j"]), jnp.asarray(tr["y"]))
    va_j, va_y = jnp.asarray(va["j"]), jnp.asarray(va["y"])

    def validation(params):
        pred, _ = forecast(params["theta"], va_j, va_y)
        return jnp.sqrt(jnp.mean((pred[:, k:] - va_y[:, k:]) ** 2))

    best = None
    for lr in cfg["learning_rate_grid"]:
        params = {
            "theta": model.init(jax.random.PRNGKey(seed), cfg["init_jitter"]),
            "z": jnp.zeros((n, 2)),
        }
        result = fit(
            train_loss,
            params,
            data,
            TrainingConfig(
                steps=cfg["steps"],
                learning_rate=lr,
                batch_size=None,
                eval_every=cfg["eval_every"],
                clip_norm=cfg["clip_norm"],
                seed=seed,
            ),
            validation_fn=validation,
        )
        log(
            f"    physics lr={lr}: val={result.best_validation:.4f} step={result.best_step} "
            f"failed={result.failed} t={result.wall_time_s:.0f}s"
        )
        if np.isfinite(result.best_validation) and (
            best is None or result.best_validation < best[0].best_validation
        ):
            best = (result, lr)
    result, lr = best
    theta = result.params["theta"]
    out = {
        "learning_rate": lr,
        "best_validation": result.best_validation,
        "best_step": result.best_step,
        "failed": result.failed,
        "wall_time_s": result.wall_time_s,
        "n_params": 7,
        "rate_constants": dict(
            zip(
                ("sei", "crack", "dead", "rec", "elec", "dry"),
                np.exp(np.asarray(theta["log_rates"])).tolist(),
                strict=True,
            )
        ),
        "sites": float(np.exp(theta["log_sites"])),
        "test": {},
        "predictions": {},
    }
    check = config["physics"]["check_solver"]
    tight_model = LiMetalCycleModel(
        solver=SolverConfig(
            check["method"], rtol=check["rtol"], atol=check["atol"], max_steps=check["max_steps"]
        )
    )
    for name in ("test_in", "test_extrap"):
        te = split[name]
        j, y = jnp.asarray(te["j"]), jnp.asarray(te["y"])
        pred, z = forecast(theta, j, y)
        metrics = forecast_metrics(te["y"], pred, k)
        ce_tight, states = jax.vmap(
            lambda zz, jj: tight_model.simulate(theta, zz, jj, config["data"]["n_cycles"])
        )(z, j)
        metrics["solver_check_max_abs_diff"] = float(
            jnp.max(jnp.abs(100.0 * (1.0 - ce_tight) - pred))
        )
        states = np.asarray(states)
        idx = {s: i for i, s in enumerate(LI_METAL_SPECIES)}

        def corr(a, b):
            return float(np.corrcoef(np.ravel(a[:, k:]), np.ravel(b[:, k:]))[0, 1])

        metrics["state_correlation"] = {
            "dead_lithium": corr(states[:, :, idx["D"]], te["dead"]),
            "sei": corr(states[:, :, idx["S"]], te["sei"]),
            "electrolyte": corr(states[:, :, idx["E"]], te["electrolyte"]),
        }
        out["test"][name] = metrics
        out["predictions"][name] = np.asarray(pred)
    return out


# ============================================================================ GRU
def run_gru(split, config, seed) -> dict:
    cfg = config["gru"]
    k, n_cycles = config["data"]["observed_cycles"], config["data"]["n_cycles"]
    tr, va = split["train"], split["val"]
    mean, std = float(tr["y"].mean()), float(tr["y"].std())
    j_scale = max(config["data"]["train_currents"])

    def scaled(cells):
        return jnp.asarray((cells["y"] - mean) / std), jnp.asarray(cells["j"][:, None] / j_scale)

    y_tr, c_tr = scaled(tr)
    y_va, c_va = scaled(va)
    best = None
    for hidden in cfg["hidden_grid"]:
        for lr in cfg["learning_rate_grid"]:
            params, apply = make_gru_forecaster(jax.random.PRNGKey(seed), 1, hidden)

            def rollout(p, y, c, apply=apply):
                return jax.vmap(lambda yy, cc: apply(p, yy[:k], cc, n_cycles))(y, c)

            def validation(p, rollout=rollout):
                return jnp.sqrt(jnp.mean((rollout(p, y_va, c_va)[:, k:] - y_va[:, k:]) ** 2)) * std

            result = fit(
                lambda p, b, rollout=rollout: jnp.mean((rollout(p, b[0], b[1]) - b[0]) ** 2),
                params,
                (y_tr, c_tr),
                TrainingConfig(
                    steps=cfg["steps"],
                    learning_rate=lr,
                    batch_size=None,
                    eval_every=cfg["eval_every"],
                    clip_norm=cfg["clip_norm"],
                    weight_decay=cfg["weight_decay"],
                    seed=seed,
                ),
                validation_fn=validation,
            )
            if np.isfinite(result.best_validation) and (
                best is None or result.best_validation < best[0].best_validation
            ):
                best = (result, hidden, lr, rollout)
    result, hidden, lr, rollout = best
    log(
        f"    gru hidden={hidden} lr={lr}: val={result.best_validation:.4f} step={result.best_step}"
    )
    n_params = int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(result.params)))
    out = {
        "learning_rate": lr,
        "hidden": hidden,
        "best_validation": result.best_validation,
        "best_step": result.best_step,
        "failed": result.failed,
        "wall_time_s": result.wall_time_s,
        "n_params": n_params,
        "test": {},
        "predictions": {},
    }
    for name in ("test_in", "test_extrap"):
        y, c = scaled(split[name])
        pred = np.asarray(rollout(result.params, y, c)) * std + mean
        out["test"][name] = forecast_metrics(split[name]["y"], pred, k)
        out["predictions"][name] = pred
    return out


# ============================================================================ simple baselines
def ridge_features(cells, k):
    j = cells["j"][:, None]
    return np.concatenate([cells["y"][:, :k], j, j**2], axis=1)


def run_ridge(split, config) -> dict:
    k = config["data"]["observed_cycles"]
    tr, va = split["train"], split["val"]
    scaler = StandardScaler().fit(ridge_features(tr, k))
    best = None
    for alpha in config["ridge"]["alpha_grid"]:
        reg = Ridge(alpha=alpha).fit(scaler.transform(ridge_features(tr, k)), tr["y"][:, k:])
        val = float(
            np.sqrt(
                np.mean(
                    (reg.predict(scaler.transform(ridge_features(va, k))) - va["y"][:, k:]) ** 2
                )
            )
        )
        if best is None or val < best[0]:
            best = (val, alpha, reg)
    val, alpha, reg = best
    out = {"alpha": alpha, "best_validation": val, "test": {}, "predictions": {}}
    for name in ("test_in", "test_extrap"):
        te = split[name]
        pred = np.concatenate(
            [te["y"][:, :k], reg.predict(scaler.transform(ridge_features(te, k)))], axis=1
        )
        out["test"][name] = forecast_metrics(te["y"], pred, k)
        out["predictions"][name] = pred
    return out


def run_trivial(split, config) -> dict:
    k = config["data"]["observed_cycles"]
    tr = split["train"]
    out = {
        "train_mean_same_current": {"test": {}, "predictions": {}},
        "persistence": {"test": {}, "predictions": {}},
    }
    for name in ("test_in", "test_extrap"):
        te = split[name]
        nearest = [tr["j"][np.argmin(np.abs(tr["j"] - j))] for j in te["j"]]
        mean_curve = np.stack([tr["y"][tr["j"] == j].mean(axis=0) for j in nearest])
        persistence = np.repeat(
            te["y"][:, k - 5 : k].mean(axis=1, keepdims=True), te["y"].shape[1], axis=1
        )
        for model, pred in (("train_mean_same_current", mean_curve), ("persistence", persistence)):
            out[model]["test"][name] = forecast_metrics(te["y"], pred, k)
            out[model]["predictions"][name] = pred
    return out


# ============================================================================ driver
def run(config: dict, resume: bool) -> None:
    path = OUT / "results.json"
    if path.exists() and not resume:
        path.unlink()
    for replicate in config["data"]["replicates"]:
        for n_train in config["data"]["n_train"]:
            done = json.loads(path.read_text()) if path.exists() else []
            if any(
                r["replicate"] == replicate
                and r["n_train"] == n_train
                and r["model"] == "birn_physics"
                for r in done
            ):
                continue
            split = make_split(config, n_train, replicate)
            log(f"replicate {replicate} n_train {n_train} (val {len(split['val']['j'])})")
            seed = 10 * replicate + 1
            results = {"gru": run_gru(split, config, seed), "ridge": run_ridge(split, config)}
            results.update(run_trivial(split, config))
            results["birn_physics"] = run_physics(split, config, seed)  # last: marks the run done
            predictions = {}
            for model in ("gru", "ridge", "train_mean_same_current", "persistence", "birn_physics"):
                res = results[model]
                for name, pred in res.pop("predictions").items():
                    predictions[f"{model}__{name}"] = pred
                append(path, {"replicate": replicate, "n_train": n_train, "model": model, **res})
                rmse_in, rmse_ex = (res["test"][t]["rmse"] for t in ("test_in", "test_extrap"))
                log(f"  {model}: in={rmse_in:.3f} extrap={rmse_ex:.3f}")
            for name in ("test_in", "test_extrap"):
                predictions[f"truth__{name}"] = split[name]["y"]
                predictions[f"current__{name}"] = split[name]["j"]
            np.savez_compressed(OUT / f"predictions_rep{replicate}_n{n_train}.npz", **predictions)


def summarize(config: dict) -> dict:
    rows = json.loads((OUT / "results.json").read_text())
    table, readings = {}, {}
    for name in ("test_in", "test_extrap"):
        for n_train in config["data"]["n_train"]:
            stats = {}
            for model in MODELS:
                values = [
                    r["test"][name]["rmse"]
                    for r in rows
                    if r["model"] == model and r["n_train"] == n_train
                ]
                if values:
                    stats[model] = {
                        "mean": float(np.mean(values)),
                        "sd": float(np.std(values, ddof=1)),
                        "n": len(values),
                        "late_mean": float(
                            np.mean(
                                [
                                    r["test"][name]["rmse_late"]
                                    for r in rows
                                    if r["model"] == model and r["n_train"] == n_train
                                ]
                            )
                        ),
                    }
            key = f"{name}/n{n_train}"
            table[key] = stats
            baselines = {m: s for m, s in stats.items() if m != "birn_physics"}
            best_name = min(baselines, key=lambda m: baselines[m]["mean"])
            diff = baselines[best_name]["mean"] - stats["birn_physics"]["mean"]
            margin = baselines[best_name]["sd"] + stats["birn_physics"]["sd"]
            readings[key] = {
                "best_baseline": best_name,
                "improvement": diff,
                "margin": margin,
                "verdict": "clearly better"
                if diff > margin
                else ("clearly worse" if diff < -margin else "not distinguishable"),
            }
    few = any(
        readings[f"test_in/n{n}"]["verdict"] == "clearly better"
        for n in (4, 8)
        if f"test_in/n{n}" in readings
    )
    extrap = any(
        v["verdict"] == "clearly better" for k, v in readings.items() if k.startswith("test_extrap")
    )
    decision = "STRONG GO" if few and extrap else ("GO" if few or extrap else "NO-GO")
    corr = {}
    for name in ("test_in", "test_extrap"):
        for state in ("dead_lithium", "sei", "electrolyte"):
            values = [
                r["test"][name]["state_correlation"][state]
                for r in rows
                if r["model"] == "birn_physics"
            ]
            corr[f"{name}/{state}"] = {"mean": float(np.mean(values)), "min": float(np.min(values))}
    physics = [r for r in rows if r["model"] == "birn_physics"]
    return {
        "table": table,
        "readings": readings,
        "gate": {"few_data": few, "extrapolation": extrap, "decision": decision},
        "state_correlation": corr,
        "solver_check_max_abs_diff": max(
            r["test"][n]["solver_check_max_abs_diff"]
            for r in physics
            for n in ("test_in", "test_extrap")
        ),
        "failed_runs": int(sum(bool(r.get("failed")) for r in rows)),
        "mean_train_time_s": {
            m: float(np.mean([r["wall_time_s"] for r in rows if r["model"] == m]))
            for m in ("birn_physics", "gru")
        },
    }


COLORS = {
    "birn_physics": "#257de0",
    "gru": "#00b894",
    "ridge": "#f47230",
    "train_mean_same_current": "#f2a600",
    "persistence": "#666666",
}
LABELS = {
    "birn_physics": "BIRN-Physics",
    "gru": "GRU",
    "ridge": "ridge",
    "train_mean_same_current": "training mean (same j)",
    "persistence": "persistence",
}


def make_figure(config: dict, summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = config["data"]["observed_cycles"]
    sizes = config["data"]["n_train"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    titles = {
        "test_in": "(a) In-distribution cells (j = 0.5, 1, 2)",
        "test_extrap": "(b) Extrapolation to unseen j = 3",
    }
    for ax, name in zip(axes[0], ("test_in", "test_extrap"), strict=True):
        for model in MODELS:
            means = [summary["table"][f"{name}/n{n}"][model]["mean"] for n in sizes]
            sds = [summary["table"][f"{name}/n{n}"][model]["sd"] for n in sizes]
            ax.errorbar(
                sizes,
                means,
                yerr=sds,
                marker="o",
                ms=6,
                lw=2,
                capsize=3,
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_xlabel("training cells")
        ax.set_ylabel("forecast RMSE of CE (percentage points)")
        ax.set_title(titles[name], loc="left", fontsize=10, color="#191919")
        ax.grid(True, which="both", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[0, 0].legend(fontsize=8, frameon=False)
    preds = np.load(OUT / f"predictions_rep0_n{sizes[1]}.npz")
    cycles = np.arange(1, config["data"]["n_cycles"] + 1)
    for ax, name, title in zip(
        axes[1],
        ("test_in", "test_extrap"),
        (
            f"(c) Example forecast, in-distribution (replicate 0, {sizes[1]} training cells)",
            f"(d) Example forecast, j = 3 (replicate 0, {sizes[1]} training cells)",
        ),
        strict=True,
    ):
        truth, current = preds[f"truth__{name}"], preds[f"current__{name}"]
        cell = int(np.argmax(current)) if name == "test_in" else 0
        ax.plot(cycles, 100 - truth[cell], color="#191919", lw=1.5, label="simulated cell (truth)")
        for model in ("birn_physics", "gru", "ridge"):
            ax.plot(
                cycles[k:],
                100 - preds[f"{model}__{name}"][cell, k:],
                color=COLORS[model],
                lw=2,
                label=LABELS[model],
            )
        ax.axvline(k + 0.5, color="#666666", ls="--", lw=1)
        ax.text(k + 2, ax.get_ylim()[0], "forecast →", fontsize=8, color="#666666", va="bottom")
        ax.set_xlabel("cycle")
        ax.set_ylabel("CE (%)")
        ax.set_title(f"{title}, j = {current[cell]:g}", loc="left", fontsize=10, color="#191919")
        ax.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    axes[1, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        f"phase4a-physics-gonogo-v1 (synthetic cells; mean ± SD over 3 replicates) — "
        f"decision: {summary['gate']['decision']}",
        x=0.01,
        ha="left",
        fontsize=11,
        color="#191919",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["run", "summary"], required=True)
    parser.add_argument("--config", default=str(REPO / "configs" / "phase4a_physics_gonogo.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize(config)
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(config, summary, OUT / "phase4a_physics_gonogo.png")
        log(json.dumps({"gate": summary["gate"], "readings": summary["readings"]}, indent=1))
        return
    metadata = run_metadata(REPO)
    suffix = "_resume" if args.resume else ""
    write_manifest(OUT / f"manifest{suffix}.json", metadata=metadata, config=config)
    sha, dirty = metadata["git"]["sha"][:10], metadata["git"]["dirty"]
    log(f"start at git {sha} dirty={dirty} resume={args.resume}")
    run(config, args.resume)
    log("done run")


if __name__ == "__main__":
    main()
