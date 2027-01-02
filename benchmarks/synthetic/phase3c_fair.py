"""Phase 3c: fair re-comparison with variable projection for every trained model.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase3c_fair.json.

Usage (repository root)::

    python benchmarks/synthetic/phase3c_fair.py --part static [--resume]
    python benchmarks/synthetic/phase3c_fair.py --part sequence [--resume]
    python benchmarks/synthetic/phase3c_fair.py --part summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_pilot as p2  # noqa: E402
import phase3_comparison as p3  # noqa: E402
import phase3b_quickfix as p3b  # noqa: E402

from birn.baselines import (  # noqa: E402
    make_gru,
    make_mlp_features,
    make_neural_ode_sequence,
    make_neural_ode_static,
)
from birn.metrics import mse, nrmse, r2_score, rmse  # noqa: E402
from birn.network import count_parameters  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402
from birn.training import FitResult, TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase3c"
SOLVED = ("birn", "neural_ode")


# ============================================================================ feature models
def build(part, variant, config, key, n_inputs, solver=None):
    """Return ``(params, features, n_states)``. Static: ``features(p, X) -> (n, F)``;
    sequence: ``features(p, u) -> (T, F)``."""
    family = variant["family"]
    if family == "birn":
        model = p3b.make_model(part, variant, config, n_inputs, solver)
        n_states = model.network.n_compartments * model.network.n_species
        return model.init(key), p3b.feature_fn(part, model), n_states
    if family == "mlp":
        params, f = make_mlp_features(key, n_inputs, variant["width"])
        return params, (lambda p, x: jax.vmap(lambda xi: f(p, xi))(x)), variant["width"]
    if family == "gru":
        params, f = make_gru(key, 1, 1, variant["hidden"], method="features")
        return params, f, variant["hidden"]
    if family == "neural_ode":
        if part == "static":
            params, f = make_neural_ode_static(
                key,
                n_inputs,
                1,
                variant["state"],
                variant["width"],
                config["reactor"]["static_horizon"],
                solver,
                method="features",
            )
            return params, (lambda p, x: jax.vmap(lambda xi: f(p, xi))(x)), variant["state"]
        params, f = make_neural_ode_sequence(
            key,
            1,
            1,
            variant["state"],
            variant["width"],
            config["reactor"]["sequence_interval"],
            solver,
            method="features",
        )
        return params, f, variant["state"]
    raise ValueError(family)


# ============================================================================ training
def train(part, variant, seed, lr, prepared, arrays, config):
    section = config[part]
    lam = config["readout"]["lambda_in_loop"]
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    params, feats, n_states = build(part, variant, config, jax.random.PRNGKey(seed), n_inputs)
    if part == "static":

        def loss(p, batch):
            f = feats(p, batch[0])
            return mse(batch[1], ridge_predict(ridge_fit(f, batch[1], lam), f))

        def validation(p):
            fitted = ridge_fit(feats(p, arrays["x_tr"]), arrays["y_tr"], lam)
            return mse(arrays["y_va"], ridge_predict(fitted, feats(p, arrays["x_va"])))

        data = (arrays["x_tr"], arrays["y_tr"])
    else:
        wash, eval_wash = section["window_washout"], section["eval_washout"]

        def loss(p, batch):
            f = jax.vmap(lambda u: feats(p, u))(batch[0])[:, wash:]
            f = f.reshape(-1, f.shape[-1])
            y = batch[1][:, wash:].reshape(-1, 1)
            return mse(y, ridge_predict(ridge_fit(f, y, lam), f))

        def validation(p):
            fitted = ridge_fit(
                feats(p, arrays["u_tr"])[eval_wash:], arrays["y_tr"][eval_wash:], lam
            )
            prediction = ridge_predict(fitted, feats(p, arrays["u_va"]))
            return nrmse(arrays["y_va"][eval_wash:], prediction[eval_wash:])

        data = arrays["windows"]
    result = fit(
        loss,
        params,
        data,
        TrainingConfig(
            steps=section["steps"],
            learning_rate=lr,
            batch_size=section["batch_size"],
            eval_every=section["eval_every"],
            clip_norm=config["training"]["clip_norm"],
            weight_decay=config["training"]["weight_decay"],
            seed=seed,
        ),
        validation_fn=validation,
    )
    # All models are reported with their (closed-form) linear readout included in the count.
    readout = variant["width"] + 1 if variant["family"] == "mlp" else 0
    return result, n_states, count_parameters(params) + readout


# ============================================================================ evaluation
def evaluate(part, variant, result, prepared, config) -> dict:
    """Closed-form readout on the training split, lambda chosen on validation, test once."""
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    _, feats, _ = build(part, variant, config, jax.random.PRNGKey(0), n_inputs)
    feats = jax.jit(feats)
    rows = slice(None) if part == "static" else slice(config["sequence"]["eval_washout"], None)
    x = {s: jnp.asarray(prepared["splits"][s][0]) for s in ("train", "val", "test")}
    y = {s: jnp.asarray(prepared["splits"][s][1])[rows] for s in ("train", "val", "test")}
    f = {s: feats(result.params, x[s])[rows] for s in x}
    best = None
    for lam in config["readout"]["final_lambda_grid"]:
        fitted = ridge_fit(f["train"], y["train"], lam)
        val = float(mse(y["val"], ridge_predict(fitted, f["val"])))
        if best is None or val < best[0]:
            best = (val, lam, fitted)
    _, lam, fitted = best
    prediction = ridge_predict(fitted, f["test"])
    test = metrics_for(part, y["test"], prediction)
    test["lambda"] = lam
    test["readout_weight_norm"] = float(jnp.linalg.norm(fitted["weight"]))
    test["n_features"] = int(f["train"].shape[1])
    if variant["family"] in SOLVED:
        template, tight_feats, _ = build(
            part, variant, config, jax.random.PRNGKey(0), n_inputs, p2.check_solver(config)
        )
        tight_f = jax.jit(tight_feats)(p3.transplant(template, result.params), x["test"])[rows]
        tight_prediction = ridge_predict(fitted, tight_f)
        test["solver_check_max_abs_output_diff"] = float(
            jnp.max(jnp.abs(tight_prediction - prediction))
        )
        test["solver_check_metrics"] = metrics_for(part, y["test"], tight_prediction)
    return test


def metrics_for(part, y_true, y_pred) -> dict:
    if part == "static":
        return {"rmse": float(rmse(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}
    return {"nrmse": float(nrmse(y_true, y_pred))}


# ============================================================================ runs
def params_path(part, name, lr) -> Path:
    return OUT / "params" / f"{part}_{name}_seed0_lr{lr}.npz"


def run(part, config, path) -> None:
    section = config[part]
    prepared = (p2.static_data if part == "static" else p2.sequence_data)(section["task"], section)
    arrays = p3b.data_arrays(part, prepared, config)
    existing = json.loads(path.read_text()) if path.exists() else []
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    for name, variant in section["variants"].items():
        grid = {}
        for lr in config["learning_rate_grid"]:
            row = p3.find_row(existing, kind="lr_selection", model=name, learning_rate=lr)
            if row is not None and params_path(part, name, lr).exists():
                template, _, _ = build(part, variant, config, jax.random.PRNGKey(0), n_inputs)
                result = FitResult(
                    params=p3.load_params(params_path(part, name, lr), template),
                    best_step=row["best_step"],
                    best_validation=row["best_validation"],
                    history=row.get("history", {}),
                    failed=row["failed"],
                    wall_time_s=row["wall_time_s"],
                    compile_time_s=row["compile_time_s"],
                )
                grid[lr] = (result, row["n_states"], row["n_params"])
                p2.log(f"{part} {name} seed0 lr={lr}: resumed")
                continue
            result, n_states, n_params = train(part, variant, 0, lr, prepared, arrays, config)
            grid[lr] = (result, n_states, n_params)
            p3.save_params(params_path(part, name, lr), result.params)
            row = p3.record("lr_selection", part, name, 0, lr, result, n_states, n_params)
            row["history"] = result.history
            p2.append_result(path, row)
            p2.log(
                f"{part} {name} seed0 lr={lr}: val={result.best_validation:.4g} "
                f"step={result.best_step} failed={result.failed} t={result.wall_time_s:.0f}s"
            )
        finite = {lr: r for lr, r in grid.items() if np.isfinite(r[0].best_validation)}
        if not finite:
            p2.log(f"{part} {name}: every learning rate failed")
            continue
        best_lr = min(finite, key=lambda lr: finite[lr][0].best_validation)
        for seed in config["seeds"]:
            if p3.find_row(existing, kind="final", model=name, seed=seed) is not None:
                continue
            if seed == 0:
                result, n_states, n_params = grid[best_lr]
            else:
                result, n_states, n_params = train(
                    part, variant, seed, best_lr, prepared, arrays, config
                )
            test = evaluate(part, variant, result, prepared, config)
            p2.append_result(
                path,
                p3.record("final", part, name, seed, best_lr, result, n_states, n_params, test),
            )
            p2.log(
                f"{part} {name} seed{seed} lr={best_lr}: test={test} t={result.wall_time_s:.0f}s"
            )


# ============================================================================ summary
METRIC = {"static": ("r2", "max"), "sequence": ("nrmse", "min")}


def summarize() -> dict:
    summary = {}
    for part, (metric, direction) in METRIC.items():
        path = OUT / f"results_{part}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        groups = {}
        for r in rows:
            if r["kind"] != "final":
                continue
            g = groups.setdefault(r["model"], {"values": [], "times": [], "meta": {}})
            g["values"].append(r["test"][metric])
            g["times"].append(r["wall_time_s"])
            g["meta"] = {k: r[k] for k in ("n_params", "n_states", "learning_rate")}
        stats = {
            m: {
                "mean": float(np.mean(g["values"])),
                "sd": float(np.std(g["values"], ddof=1)) if len(g["values"]) > 1 else 0.0,
                "n": len(g["values"]),
                "mean_time_s": float(np.mean(g["times"])),
                **g["meta"],
            }
            for m, g in groups.items()
        }
        comparisons = {}
        for a in (m for m in stats if m.startswith("birn")):
            for b in (m for m in stats if not m.startswith("birn")):
                diff = stats[a]["mean"] - stats[b]["mean"]
                diff = diff if direction == "max" else -diff
                margin = stats[a]["sd"] + stats[b]["sd"]
                verdict = (
                    "clearly better"
                    if diff > margin
                    else ("clearly worse" if diff < -margin else "not distinguishable")
                )
                comparisons[f"{a} vs {b}"] = {
                    "difference": diff,
                    "margin": margin,
                    "verdict": verdict,
                }
        summary[part] = {"metric": metric, "groups": stats, "comparisons": comparisons}
    return summary


def make_figure(summary, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"birn": "#257de0", "mlp": "#00b894", "gru": "#00b894", "node": "#f2a600"}
    titles = {
        "static": "Friedman #1 — test R² (higher is better)",
        "sequence": "NARMA-10 — test NRMSE (lower is better)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for ax, part in zip(axes, ("static", "sequence"), strict=True):
        stats = summary[part]["groups"]
        _, direction = METRIC[part]
        labels = sorted(stats, key=lambda m: stats[m]["mean"], reverse=(direction == "max"))
        for y, m in enumerate(labels):
            c = next(v for k, v in colors.items() if m.startswith(k))
            if part == "static":  # truncated axis: points, not bars (bars must start at 0)
                ax.errorbar(
                    stats[m]["mean"],
                    y,
                    xerr=stats[m]["sd"],
                    fmt="o",
                    color=c,
                    ms=7,
                    ecolor="#191919",
                    elinewidth=1,
                    capsize=3,
                )
            else:
                ax.barh(
                    y,
                    stats[m]["mean"],
                    xerr=stats[m]["sd"],
                    color=c,
                    alpha=0.85,
                    height=0.6,
                    error_kw={"elinewidth": 1, "ecolor": "#191919"},
                )
            ax.text(
                stats[m]["mean"] + stats[m]["sd"],
                y,
                f"  {stats[m]['mean']:.3f} ({stats[m]['n_params']} p)",
                va="center",
                fontsize=7,
                color="#191919",
            )
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(titles[part], loc="left", fontsize=10, color="#191919")
        ax.grid(True, axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=7)
        lo = min(stats[m]["mean"] for m in stats)
        if part == "static":
            ax.set_xlim(max(0.0, lo - 0.02), 0.975)
            ax.axvline(0.958, color="#666666", ls="--", lw=1)
            ax.text(0.958, len(labels) - 0.55, " noise ceiling ≈ 0.96", fontsize=7, color="#666666")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for lab, c in (
            ("BIRN", colors["birn"]),
            ("MLP / GRU", colors["mlp"]),
            ("Neural ODE", colors["node"]),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        "phase3c-fair-v1 — all models trained with variable projection "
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
    parser.add_argument("--part", choices=["static", "sequence", "summary"], required=True)
    parser.add_argument("--config", default=str(REPO / "configs" / "phase3c_fair.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize()
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(summary, OUT / "phase3c_fair.png")
        for part in ("static", "sequence"):
            p2.log(f"{part}: {json.dumps(summary[part]['comparisons'], indent=1)}")
        return
    part = args.part
    metadata = run_metadata(REPO)
    suffix = "_resume" if args.resume else ""
    write_manifest(
        OUT / f"manifest_{part}{suffix}.json", metadata=metadata, config=config, part=part
    )
    p2.log(
        f"start {part} at git {metadata['git']['sha'][:10]} dirty={metadata['git']['dirty']} "
        f"resume={args.resume}"
    )
    path = OUT / f"results_{part}.json"
    if path.exists() and not args.resume:
        path.unlink()
    run(part, config, path)
    p2.log(f"done {part}")


if __name__ == "__main__":
    main()
