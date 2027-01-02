"""Phase 4b: capacity-retention and smoothed-inefficiency forecasting on the Sakuu dataset.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase4b_sakuu_forecast.json.
Requires ``data/processed/sakuu_cycles.csv`` (benchmarks/batteries/sakuu_audit.py).

Usage (repository root)::

    python benchmarks/batteries/phase4b_sakuu_forecast.py --part run --split leave_one_cell_out
    python benchmarks/batteries/phase4b_sakuu_forecast.py --part run --split leave_one_group_out
    python benchmarks/batteries/phase4b_sakuu_forecast.py --part summary

Runs are resumable (``--resume``): each finished fold is appended to the results file.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from birn import SolverConfig  # noqa: E402
from birn.baselines import make_gru_forecaster  # noqa: E402
from birn.physics import FullCellFadeModel  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.training import TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase4b"
NOMINAL_AH = {"G1": 3.8e-3, "G2": 1.0, "G3": 1.0, "G4": 0.327}  # data article, Table 1
TARGETS = ("retention", "inefficiency")
START = {"retention": 1, "inefficiency": 20}  # first regular cycle with a defined value
MODELS = ("birn_physics", "gru", "ridge", "train_mean", "linear", "persistence")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ============================================================================ data
def load_cells(config: dict) -> list[dict]:
    """Per-cell target series indexed by regular cycle r = 1..R (arrays hold r-1)."""
    rows: dict[str, list] = {}
    with (REPO / config["data"]["table"]).open() as handle:
        for row in csv.DictReader(handle):
            if row["flag_formation"] == "1" or row["flag_missing_capacity"] == "1":
                continue
            rows.setdefault(row["cell_id"], []).append(row)
    cells = []
    for cell_id, items in sorted(rows.items()):
        items.sort(key=lambda r: int(r["cycle_index"]))
        index = np.array([int(r["cycle_index"]) for r in items])
        if not np.array_equal(index, np.arange(2, 2 + len(items))):
            raise ValueError(f"{cell_id}: regular cycles are not contiguous")
        items = items[: config["data"]["max_cycles"]]
        q_d = np.array([float(r["discharge_capacity_Ah"]) for r in items])
        q_c = np.array([float(r["charge_capacity_Ah"]) for r in items])
        group = items[0]["protocol_id"]
        rate = float(np.median([float(r["charge_current_A"]) for r in items])) / NOMINAL_AH[group]
        rate = min((0.2, 1.0 / 3.0, 0.5), key=lambda c: abs(c - rate))
        relative = q_d / np.median(q_d[:5])
        retention = np.array(
            [100.0 * np.median(relative[max(0, i - 8) : i + 1]) for i in range(len(q_d))]
        )
        inefficiency = np.full(len(q_d), np.nan)
        for i in range(19, len(q_d)):
            inefficiency[i] = 100.0 * (1.0 - q_d[i - 19 : i + 1].sum() / q_c[i - 19 : i + 1].sum())
        cells.append(
            {
                "cell_id": cell_id,
                "group": group,
                "j": rate / 0.2,
                "n": len(q_d),
                "retention": retention,
                "inefficiency": inefficiency,
            }
        )
    return cells


def folds(cells: list[dict], split: str) -> list[tuple[str, list[int]]]:
    if split == "leave_one_cell_out":
        return [(c["cell_id"], [i]) for i, c in enumerate(cells)]
    groups = sorted({c["group"] for c in cells})
    return [(g, [i for i, c in enumerate(cells) if c["group"] == g]) for g in groups]


def padded(cells: list[dict], target: str, length: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((len(cells), length))
    mask = np.zeros((len(cells), length))
    for i, cell in enumerate(cells):
        series = cell[target][:length]
        ok = np.isfinite(series)
        values[i, : len(series)][ok] = series[ok]
        mask[i, : len(series)][ok] = 1.0
    return values, mask


def cell_errors(cell: dict, target: str, prediction: np.ndarray, k: int, cap: int) -> dict:
    """RMSE over forecast cycles r = k+1 .. min(n, cap); ``prediction[r-1]`` is cycle r."""
    end = min(cell["n"], cap)
    err = prediction[k:end] - cell[target][k:end]

    def rmse(e):
        return float(np.sqrt(np.mean(e**2))) if e.size else float("nan")

    return {
        "rmse": rmse(err),
        "rmse_early": rmse(err[: max(0, 250 - k)]),
        "rmse_late": rmse(err[max(0, 250 - k) :]),
        "n_forecast": int(err.size),
    }


# ============================================================================ simple baselines
def observed(cell: dict, target: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cycles and values available at the forecast origin (r <= k)."""
    r = np.arange(START[target], k + 1)
    return r, cell[target][START[target] - 1 : k]


def level(cell, target, k) -> float:
    return float(np.mean(observed(cell, target, k)[1][-10:]))


def predict_simple(train: list[dict], cell: dict, target: str, k: int, length: int) -> dict:
    r_all = np.arange(1, length + 1)
    r_obs, y_obs = observed(cell, target, k)
    slope, intercept = np.polyfit(r_obs[-30:], y_obs[-30:], 1)
    base = level(cell, target, k)
    curves = []
    for other in train:
        series = np.full(length, np.nan)
        series[: min(other["n"], length)] = other[target][:length]
        ref = level(other, target, k)
        curves.append(series / ref if target == "retention" else series - ref)
    with np.errstate(invalid="ignore"):
        stacked = np.stack(curves)
        count = np.sum(np.isfinite(stacked), axis=0)
        mean = np.where(count > 0, np.nansum(stacked, axis=0) / np.maximum(count, 1), np.nan)
    last = np.flatnonzero(np.isfinite(mean))[-1]
    mean[last + 1 :] = mean[last]
    train_mean = base * mean if target == "retention" else base + mean
    return {
        "persistence": np.full(length, base),
        "linear": slope * r_all + intercept,
        "train_mean": train_mean,
    }


def ridge_features(cell: dict, target: str, k: int) -> np.ndarray:
    r_obs, y_obs = observed(cell, target, k)
    return np.array(
        [
            level(cell, target, k),
            np.polyfit(r_obs[-30:], y_obs[-30:], 1)[0],
            np.polyfit(r_obs, y_obs, 1)[0],
            float(np.mean(y_obs[:10])),
            cell["j"],
        ]
    )


def predict_ridge(train, tests, target, k, length, cfg) -> list[np.ndarray]:
    scaler = StandardScaler().fit(np.stack([ridge_features(c, target, k) for c in train]))
    x_train = scaler.transform(np.stack([ridge_features(c, target, k) for c in train]))
    x_test = scaler.transform(np.stack([ridge_features(c, target, k) for c in tests]))
    horizons, deltas = [k], [np.zeros(len(tests))]
    for r in range(k + 10, length + 1, 10):
        rows = [i for i, c in enumerate(train) if c["n"] >= r]
        if len(rows) < cfg["min_cells_per_horizon"]:
            break
        y = np.array([train[i][target][r - 1] - level(train[i], target, k) for i in rows])
        model = RidgeCV(alphas=cfg["alphas"]).fit(x_train[rows], y)
        horizons.append(r)
        deltas.append(model.predict(x_test))
    deltas = np.stack(deltas, axis=1)
    r_all = np.arange(1, length + 1)
    return [
        level(c, target, k) + np.interp(r_all, horizons, deltas[i]) for i, c in enumerate(tests)
    ]


# ============================================================================ GRU
def predict_gru(train, tests, target, ks, length, cfg, fold_seed) -> dict:
    """Return ``{k: [prediction per test cell]}`` averaged over seeds."""
    start = START[target]
    steps_total = length - start + 1
    rng = np.random.default_rng(fold_seed)
    order = rng.permutation(len(train))
    n_val = min(cfg["inner_validation_cells"], max(1, len(train) // 4))
    val_cells = [train[i] for i in order[:n_val]]
    fit_cells = [train[i] for i in order[n_val:]]
    values, mask = padded(fit_cells, target, length)
    mean = float(np.sum(values * mask) / np.sum(mask))
    std = float(np.sqrt(np.sum(mask * (values - mean) ** 2) / np.sum(mask)))

    def arrays(cells):
        v, m = padded(cells, target, length)
        return (
            jnp.asarray(((v - mean) / std)[:, start - 1 :]),
            jnp.asarray(m[:, start - 1 :]),
            jnp.asarray(np.array([[c["j"] / 2.5] for c in cells])),
        )

    y_fit, m_fit, c_fit = arrays(fit_cells)
    y_val, m_val, c_val = arrays(val_cells)
    y_test, _, c_test = arrays(tests)
    sums = {k: np.zeros((len(tests), length)) for k in ks}
    for seed in cfg["seeds"]:
        params, apply = make_gru_forecaster(
            jax.random.PRNGKey(1000 * fold_seed + seed), 1, cfg["hidden"]
        )

        def rollout(p, y, c, k, apply=apply):
            n_obs = k - start + 1
            return jax.vmap(lambda yy, cc: apply(p, yy[:n_obs], cc, steps_total))(y, c)

        def masked_mse(p, y, m, c, forecast_only, rollout=rollout):
            total = 0.0
            for k in ks:
                weights = m.at[:, : k - start + 1].set(0.0) if forecast_only else m
                total = total + jnp.sum(weights * (rollout(p, y, c, k) - y) ** 2) / jnp.sum(weights)
            return total / len(ks)

        result = fit(
            lambda p, b, masked_mse=masked_mse: masked_mse(p, b[0], b[1], b[2], False),
            params,
            (y_fit, m_fit, c_fit),
            TrainingConfig(
                steps=cfg["steps"],
                learning_rate=cfg["learning_rate"],
                batch_size=None,
                eval_every=cfg["eval_every"],
                clip_norm=cfg["clip_norm"],
                weight_decay=cfg["weight_decay"],
                seed=seed,
            ),
            validation_fn=lambda p, masked_mse=masked_mse: masked_mse(p, y_val, m_val, c_val, True),
        )
        for k in ks:
            pred = np.asarray(rollout(result.params, y_test, c_test, k)) * std + mean
            sums[k][:, start - 1 :] += pred / len(cfg["seeds"])
    return {k: list(sums[k]) for k in ks}


# ============================================================================ BIRN-Physics
def physics_setup(config: dict, length: int):
    cfg = config["models"]["birn_physics"]
    model = FullCellFadeModel()
    prior = cfg["latent_prior"]

    def predict(theta, z, j, n):
        return 100.0 * model.simulate(theta, z, j, n)[0]

    def train_loss(params, batch):
        index, j, y, m = batch
        pred = jax.vmap(lambda z, jj: predict(params["theta"], z, jj, length))(
            params["z"][index], j
        )
        return jnp.sum(m * (pred - y) ** 2) / jnp.sum(m) + prior * jnp.mean(params["z"][index] ** 2)

    inner = optax.adam(cfg["inner_learning_rate"])

    def make_forecast(k: int):
        def fit_latent(theta, j, y_obs):
            def loss(z):
                return jnp.mean((predict(theta, z, j, k) - y_obs) ** 2) + prior * jnp.mean(z**2)

            def step(carry, _):
                z, state = carry
                updates, state = inner.update(jax.grad(loss)(z), state)
                return (z + updates, state), None

            z0 = jnp.zeros(3)
            (z, _), _ = jax.lax.scan(step, (z0, inner.init(z0)), None, length=cfg["inner_steps"])
            return z

        @jax.jit
        def forecast(theta, j, y):
            z = jax.vmap(lambda jj, yy: fit_latent(theta, jj, yy[:k]))(j, y)
            return jax.vmap(lambda zz, jj: predict(theta, zz, jj, length))(z, j), z

        return forecast

    return model, train_loss, make_forecast


def derived_inefficiency(capacity: np.ndarray, cell: dict, k: int) -> np.ndarray:
    """Inefficiency implied by the fade model plus a per-cell offset from observed cycles."""
    length = capacity.size
    fade = np.full(length, np.nan)
    for i in range(20, length):
        fade[i] = 100.0 * (capacity[i - 20] - capacity[i]) / capacity[i - 19 : i + 1].sum()
    fade[:20] = fade[20]
    r_obs, y_obs = observed(cell, "inefficiency", k)
    offset = float(np.mean(y_obs - fade[r_obs - 1]))
    return fade + offset


def predict_physics(train, tests, ks, length, config, fold_seed) -> tuple[dict, dict]:
    cfg = config["models"]["birn_physics"]
    model, train_loss, make_forecast = physics_setup(config, length)
    y, m = padded(train, "retention", length)
    data = (
        jnp.arange(len(train)),
        jnp.asarray([c["j"] for c in train]),
        jnp.asarray(y),
        jnp.asarray(m),
    )
    params = {"theta": model.init(jax.random.PRNGKey(fold_seed)), "z": jnp.zeros((len(train), 3))}
    result = fit(
        train_loss,
        params,
        data,
        TrainingConfig(
            steps=cfg["steps"],
            learning_rate=cfg["learning_rate"],
            batch_size=None,
            eval_every=50,
            clip_norm=cfg["clip_norm"],
            seed=fold_seed,
        ),
    )
    theta = result.params["theta"]
    check = cfg["check_solver"]
    tight = FullCellFadeModel(
        solver=SolverConfig(
            check["method"], rtol=check["rtol"], atol=check["atol"], max_steps=check["max_steps"]
        )
    )
    y_test, _ = padded(tests, "retention", length)
    j_test = jnp.asarray([c["j"] for c in tests])
    predictions, info = (
        {},
        {
            "train_loss": result.best_validation,
            "failed": result.failed,
            "wall_time_s": result.wall_time_s,
            "rate_constants_per_100_cycles": np.exp(np.asarray(theta["log_rates"])).tolist(),
            "activation_reserve": float(np.exp(theta["log_reserve"])),
            "solver_check": {},
        },
    )
    for k in ks:
        pred, z = make_forecast(k)(theta, j_test, jnp.asarray(y_test))
        pred = np.asarray(pred)
        reference = jax.vmap(lambda zz, jj: 100.0 * tight.simulate(theta, zz, jj, length)[0])(
            z, j_test
        )
        info["solver_check"][str(k)] = float(np.max(np.abs(np.asarray(reference) - pred)))
        predictions[k] = {
            "retention": list(pred),
            "inefficiency": [
                derived_inefficiency(pred[i] / 100.0, c, k) for i, c in enumerate(tests)
            ],
            "z": np.asarray(z).tolist(),
        }
    return predictions, info


# ============================================================================ driver
def run(config: dict, split: str, resume: bool) -> None:
    cells = load_cells(config)
    length, cap, ks = (
        config["data"]["max_cycles"],
        config["forecast_horizon_cap"],
        config["observed_cycles"],
    )
    path = OUT / f"results_{split}.json"
    if path.exists() and not resume:
        path.unlink()
    for fold_index, (name, test_idx) in enumerate(folds(cells, split)):
        done = json.loads(path.read_text()) if path.exists() else []
        if any(r["fold"] == name for r in done):
            continue
        tests = [cells[i] for i in test_idx]
        train = [c for i, c in enumerate(cells) if i not in test_idx]
        t0 = time.perf_counter()
        physics, info = predict_physics(train, tests, ks, length, config, fold_index)
        rows, saved = [], {}
        for target in TARGETS:
            gru = predict_gru(train, tests, target, ks, length, config["models"]["gru"], fold_index)
            for k in ks:
                ridge = predict_ridge(train, tests, target, k, length, config["models"]["ridge"])
                for i, cell in enumerate(tests):
                    preds = predict_simple(train, cell, target, k, length)
                    preds.update(ridge=ridge[i], gru=gru[k][i], birn_physics=physics[k][target][i])
                    for model, prediction in preds.items():
                        rows.append(
                            {
                                "split": split,
                                "fold": name,
                                "cell_id": cell["cell_id"],
                                "group": cell["group"],
                                "target": target,
                                "k": k,
                                "model": model,
                                **cell_errors(cell, target, np.asarray(prediction), k, cap),
                            }
                        )
                        saved[f"{cell['cell_id']}__{target}__k{k}__{model}"] = np.asarray(
                            prediction
                        )
                    saved[f"{cell['cell_id']}__{target}__truth"] = cell[target]
        np.savez_compressed(OUT / f"predictions_{split}_{name}.npz", **saved)
        all_rows = [*done, {"fold": name, "physics_info": info, "rows": rows}]
        path.write_text(json.dumps(all_rows, indent=1, default=float) + "\n")
        elapsed, loss = time.perf_counter() - t0, info["train_loss"]
        log(f"{split} fold {name}: {len(tests)} test cells, train loss {loss:.3f}, {elapsed:.0f}s")


def summarize(config: dict) -> dict:
    rng = np.random.default_rng(0)
    summary = {}
    for split in config["splits"]:
        path = OUT / f"results_{split}.json"
        if not path.exists():
            continue
        folds_done = json.loads(path.read_text())
        rows = [r for f in folds_done for r in f["rows"]]
        for target in TARGETS:
            for k in config["observed_cycles"]:
                table = {}
                cells = sorted({r["cell_id"] for r in rows})
                per_model = {
                    m: np.array(
                        [
                            next(
                                r["rmse"]
                                for r in rows
                                if r["cell_id"] == c
                                and r["target"] == target
                                and r["k"] == k
                                and r["model"] == m
                            )
                            for c in cells
                        ]
                    )
                    for m in MODELS
                }
                late = {
                    m: float(
                        np.nanmean(
                            [
                                r["rmse_late"]
                                for r in rows
                                if r["target"] == target and r["k"] == k and r["model"] == m
                            ]
                        )
                    )
                    for m in MODELS
                }
                draws = rng.integers(0, len(cells), size=(5000, len(cells)))
                for m, errors in per_model.items():
                    boot = errors[draws].mean(axis=1)
                    table[m] = {
                        "macro_rmse": float(errors.mean()),
                        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                        "median": float(np.median(errors)),
                        "late_rmse": late[m],
                    }
                baselines = [m for m in MODELS if m != "birn_physics"]
                best = min(baselines, key=lambda m: table[m]["macro_rmse"])
                diff = per_model["birn_physics"] - per_model[best]
                ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
                verdict = (
                    "better" if ci[1] < 0 else ("worse" if ci[0] > 0 else "not distinguishable")
                )
                summary[f"{split}/{target}/k{k}"] = {
                    "n_cells": len(cells),
                    "models": table,
                    "best_baseline": best,
                    "birn_minus_best": {
                        "mean": float(diff.mean()),
                        "ci95": ci.tolist(),
                        "verdict": verdict,
                        "cells_birn_better": int(np.sum(diff < 0)),
                    },
                    "by_group_birn_vs_best": {
                        g: [
                            float(
                                np.mean(
                                    [
                                        per_model["birn_physics"][i]
                                        for i, c in enumerate(cells)
                                        if c.startswith(g)
                                    ]
                                )
                            ),
                            float(
                                np.mean(
                                    [
                                        per_model[best][i]
                                        for i, c in enumerate(cells)
                                        if c.startswith(g)
                                    ]
                                )
                            ),
                        ]
                        for g in sorted({c[:2] for c in cells})
                    },
                }
        summary[f"{split}/physics"] = {
            "max_solver_check": max(
                v for f in folds_done for v in f["physics_info"]["solver_check"].values()
            ),
            "failed_folds": int(sum(bool(f["physics_info"]["failed"]) for f in folds_done)),
            "mean_train_time_s": float(
                np.mean([f["physics_info"]["wall_time_s"] for f in folds_done])
            ),
            "rate_constants_median": np.median(
                [f["physics_info"]["rate_constants_per_100_cycles"] for f in folds_done], axis=0
            ).tolist(),
        }
    return summary


COLORS = {
    "birn_physics": "#257de0",
    "gru": "#00b894",
    "ridge": "#f47230",
    "train_mean": "#f2a600",
    "linear": "#9b59b6",
    "persistence": "#666666",
}
LABELS = {
    "birn_physics": "BIRN-Physics",
    "gru": "GRU",
    "ridge": "ridge",
    "train_mean": "training mean",
    "linear": "linear extrapolation",
    "persistence": "persistence",
}


def make_figure(config: dict, summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def style(ax, title):
        ax.set_title(title, loc="left", fontsize=10, color="#191919")
        ax.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    settings = [(s, k) for s in config["splits"] for k in config["observed_cycles"]]
    names = {"leave_one_cell_out": "cell out", "leave_one_group_out": "group out"}
    for ax, target, unit in zip(
        axes[0], TARGETS, ("% of initial capacity", "percentage points"), strict=True
    ):
        for mi, model in enumerate(MODELS):
            xs, means, lo, hi = [], [], [], []
            for si, (split, k) in enumerate(settings):
                entry = summary.get(f"{split}/{target}/k{k}")
                if entry is None:
                    continue
                stats = entry["models"][model]
                xs.append(si + (mi - 2.5) * 0.13)
                means.append(stats["macro_rmse"])
                lo.append(stats["macro_rmse"] - stats["ci95"][0])
                hi.append(stats["ci95"][1] - stats["macro_rmse"])
            ax.errorbar(
                xs,
                means,
                yerr=[lo, hi],
                fmt="o",
                ms=6,
                color=COLORS[model],
                ecolor=COLORS[model],
                elinewidth=1.2,
                capsize=2,
                label=LABELS[model],
            )
        ax.set_xticks(range(len(settings)), [f"{names[s]}\nK = {k}" for s, k in settings])
        ax.set_yscale("log")
        ax.set_ylabel(f"forecast RMSE ({unit})")
        tag = "ab"[TARGETS.index(target)]
        style(ax, f"({tag}) {target.capitalize()} — macro RMSE, 95% bootstrap interval over cells")
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=2)
    examples = [
        ("leave_one_group_out", "G3", "G3_Cell2"),
        ("leave_one_cell_out", "G1_Cell6", "G1_Cell6"),
    ]
    k = config["observed_cycles"][1]
    for ax, (split, fold, cell_id), tag in zip(axes[1], examples, "cd", strict=True):
        file = OUT / f"predictions_{split}_{fold}.npz"
        if not file.exists():
            continue
        data = np.load(file)
        truth = data[f"{cell_id}__retention__truth"]
        end = min(truth.size, config["forecast_horizon_cap"])
        r = np.arange(1, end + 1)
        ax.plot(r, truth[:end], color="#191919", lw=1.5, label="measured")
        for model in ("birn_physics", "gru", "ridge", "linear"):
            ax.plot(
                r[k:],
                data[f"{cell_id}__retention__k{k}__{model}"][k:end],
                color=COLORS[model],
                lw=2,
                label=LABELS[model],
            )
        ax.axvline(k + 0.5, color="#666666", ls="--", lw=1)
        ax.set_ylim(max(40.0, float(np.nanmin(truth[:end])) - 10), 112)
        ax.set_xlabel("regular cycle")
        ax.set_ylabel("capacity retention (%)")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        style(ax, f"({tag}) {cell_id}, {names[split]}, forecast from K = {k}")
    fig.suptitle(
        "phase4b-sakuu-forecast-v1 — Stanford/Sakuu Li-metal cells (real data)",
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
    parser.add_argument("--split", choices=["leave_one_cell_out", "leave_one_group_out"])
    parser.add_argument("--config", default=str(REPO / "configs" / "phase4b_sakuu_forecast.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize(config)
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(config, summary, OUT / "phase4b_sakuu_forecast.png")
        for key, value in summary.items():
            if "birn_minus_best" in value:
                log(f"{key}: best baseline {value['best_baseline']}; {value['birn_minus_best']}")
        return
    metadata = run_metadata(REPO)
    suffix = "_resume" if args.resume else ""
    write_manifest(OUT / f"manifest_{args.split}{suffix}.json", metadata=metadata, config=config)
    sha, dirty = metadata["git"]["sha"][:10], metadata["git"]["dirty"]
    log(f"start {args.split} at git {sha} dirty={dirty} resume={args.resume}")
    run(config, args.split, args.resume)
    log(f"done {args.split}")


if __name__ == "__main__":
    main()
