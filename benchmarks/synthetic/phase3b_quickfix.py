"""Phase 3b quick fixes: variable-projection training and input-bottleneck removal.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase3b_quickfix.json.

Usage (repository root)::

    python benchmarks/synthetic/phase3b_quickfix.py --part static [--resume]
    python benchmarks/synthetic/phase3b_quickfix.py --part sequence [--resume]
    python benchmarks/synthetic/phase3b_quickfix.py --part summary

Data preparation is imported from the Phase 2 script and helpers from the Phase 3 script,
both unchanged. Phase 3 results (artifacts/phase3) are read for the comparison.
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
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_pilot as p2  # noqa: E402
import phase3_comparison as p3  # noqa: E402

from birn import CompartmentNetwork, motifs  # noqa: E402
from birn.metrics import mse, nrmse, r2_score, rmse  # noqa: E402
from birn.network import SequenceReactorModel, StaticReactorModel, count_parameters  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402
from birn.training import FitResult, TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase3b"
PHASE3 = REPO / "artifacts" / "phase3"


# ============================================================================ models
def make_model(part: str, variant: dict, config: dict, n_inputs: int, solver=None):
    n = variant["n_compartments"]
    is_open = part == "sequence"
    edges = p3.edges_for(part, variant.get("topology", "default"), n)
    edge_kw = {"directed_edges": edges} if is_open else {"passive_edges": edges}
    network = CompartmentNetwork(motifs.memory_motif(), n, throughflow=is_open, **edge_kw)
    kwargs = {"input_species": tuple(variant.get("input_species", ["A"]))}
    if solver is not None:
        kwargs["solver"] = solver
    if part == "static":
        return StaticReactorModel(
            network, n_inputs=n_inputs, horizon=config["reactor"]["static_horizon"], **kwargs
        )
    return SequenceReactorModel(
        network, n_inputs=1, interval=config["reactor"]["sequence_interval"], **kwargs
    )


def feature_fn(part: str, model):
    if part == "static":
        return lambda p, x: jax.vmap(lambda xi: model.final_concentrations(p, xi).reshape(-1))(x)
    return lambda p, u: model.apply(p, u)[1].reshape(u.shape[0], -1)


def output_fn(part: str, model):
    if part == "static":
        return model.predict
    return lambda p, u: model.apply(p, u)[0]


def data_arrays(part: str, prepared: dict, config: dict) -> dict:
    """Standardized-target arrays used for training and validation."""
    if part == "static":
        (x_tr, y_tr), (x_va, y_va), _ = (prepared["splits"][s] for s in ("train", "val", "test"))
        mean, std = prepared["target_scale"]
        return {
            "x_tr": jnp.asarray(x_tr),
            "y_tr": jnp.asarray((y_tr - mean) / std),
            "x_va": jnp.asarray(x_va),
            "y_va": jnp.asarray((y_va - mean) / std),
        }
    mean, std = prepared["scale"]
    u_tr, y_tr, _ = prepared["splits"]["train"]
    u_va, y_va, _ = prepared["splits"]["val"]
    return {
        "u_tr": jnp.asarray(u_tr),
        "y_tr": jnp.asarray((y_tr - mean) / std),
        "u_va": jnp.asarray(u_va),
        "y_va": jnp.asarray((y_va - mean) / std),
        "windows": tuple(map(jnp.asarray, prepared["windows"])),
    }


def objective(part, variant, model, arrays, config):
    """Return ``(loss_fn, validation_fn, train_data)`` for Adam or variable projection."""
    section = config[part]
    feats, outputs = feature_fn(part, model), output_fn(part, model)
    alpha = config["varpro"]["alpha_in_loop"]
    varpro = variant["training"] == "varpro"
    if part == "static":
        if varpro:

            def loss(p, batch):
                f = feats(p, batch[0])
                return mse(batch[1], ridge_predict(ridge_fit(f, batch[1], alpha), f))

            def validation(p):
                fitted = ridge_fit(feats(p, arrays["x_tr"]), arrays["y_tr"], alpha)
                return mse(arrays["y_va"], ridge_predict(fitted, feats(p, arrays["x_va"])))

        else:

            def loss(p, batch):
                return mse(batch[1], outputs(p, batch[0]))

            def validation(p):
                return mse(arrays["y_va"], outputs(p, arrays["x_va"]))

        return loss, validation, (arrays["x_tr"], arrays["y_tr"])

    wash, eval_wash = section["window_washout"], section["eval_washout"]
    if varpro:

        def loss(p, batch):
            f = jax.vmap(lambda u: feats(p, u))(batch[0])[:, wash:]
            f = f.reshape(-1, f.shape[-1])
            y = batch[1][:, wash:].reshape(-1, 1)
            return mse(y, ridge_predict(ridge_fit(f, y, alpha), f))

        def validation(p):
            fitted = ridge_fit(
                feats(p, arrays["u_tr"])[eval_wash:], arrays["y_tr"][eval_wash:], alpha
            )
            prediction = ridge_predict(fitted, feats(p, arrays["u_va"]))
            return nrmse(arrays["y_va"][eval_wash:], prediction[eval_wash:])

    else:

        def loss(p, batch):
            out = jax.vmap(lambda u: outputs(p, u))(batch[0])
            return jnp.mean((out[:, wash:] - batch[1][:, wash:]) ** 2)

        def validation(p):
            return nrmse(arrays["y_va"][eval_wash:], outputs(p, arrays["u_va"])[eval_wash:])

    return loss, validation, arrays["windows"]


def train(part, variant, seed, lr, prepared, arrays, config):
    section = config[part]
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    model = make_model(part, variant, config, n_inputs)
    params = model.init(jax.random.PRNGKey(seed))
    loss, validation, train_data = objective(part, variant, model, arrays, config)
    result = fit(
        loss,
        params,
        train_data,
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
    n_states = model.network.n_compartments * model.network.n_species
    return result, n_states, count_parameters(params)


# ============================================================================ evaluation
def split_features(part, model, params, prepared):
    feats = jax.jit(feature_fn(part, model))
    return {
        s: np.asarray(feats(params, jnp.asarray(prepared["splits"][s][0])))
        for s in ("train", "val", "test")
    }


def closed_form_readout(part, feats, prepared, config):
    """Phase 3 reservoir procedure: standardize, ridge, alpha chosen on validation."""
    eval_wash = config["sequence"]["eval_washout"]
    rows = {s: (slice(None) if part == "static" else slice(eval_wash, None)) for s in feats}
    targets = {s: prepared["splits"][s][1][rows[s]] for s in feats}
    scaler = StandardScaler().fit(feats["train"][rows["train"]])
    z = {s: scaler.transform(feats[s][rows[s]]) for s in feats}
    best = None
    for alpha in config["varpro"]["final_alpha_grid"]:
        reg = Ridge(alpha=alpha).fit(z["train"], targets["train"])
        val = float(mse(targets["val"], reg.predict(z["val"]).reshape(targets["val"].shape)))
        if best is None or val < best[0]:
            best = (val, alpha, reg)

    def predict(test_features):
        return (
            best[2]
            .predict(scaler.transform(test_features[rows["test"]]))
            .reshape(targets["test"].shape)
        )

    return predict, targets["test"], best[1]


def metrics_for(part, y_true, y_pred) -> dict:
    if part == "static":
        return {"rmse": float(rmse(y_true, y_pred)), "r2": float(r2_score(y_true, y_pred))}
    return {"nrmse": float(nrmse(y_true, y_pred))}


def evaluate(part, variant, result, prepared, config) -> dict:
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    model = make_model(part, variant, config, n_inputs)
    tight_model = make_model(part, variant, config, n_inputs, p2.check_solver(config))
    if variant["training"] == "varpro":
        feats = split_features(part, model, result.params, prepared)
        predict, y_test, alpha = closed_form_readout(part, feats, prepared, config)
        prediction = predict(feats["test"])
        test = metrics_for(part, y_test, prediction)
        test["alpha"] = alpha
        tight_feats = np.asarray(
            jax.jit(feature_fn(part, tight_model))(
                result.params, jnp.asarray(prepared["splits"]["test"][0])
            )
        )
        tight_prediction = predict(tight_feats)
    else:
        if part == "static":
            x_te, y_te = prepared["splits"]["test"]
            mean, std = prepared["target_scale"]
            prediction = np.asarray(model.predict(result.params, jnp.asarray(x_te))) * std + mean
            tight_prediction = (
                np.asarray(tight_model.predict(result.params, jnp.asarray(x_te))) * std + mean
            )
            y_test = y_te
        else:
            eval_wash = config["sequence"]["eval_washout"]
            mean, std = prepared["scale"]
            u_te, y_te, _ = prepared["splits"]["test"]
            out = np.asarray(output_fn(part, model)(result.params, jnp.asarray(u_te)))
            tight = np.asarray(output_fn(part, tight_model)(result.params, jnp.asarray(u_te)))
            prediction = (out * std + mean)[eval_wash:]
            tight_prediction = (tight * std + mean)[eval_wash:]
            y_test = y_te[eval_wash:]
        test = metrics_for(part, y_test, prediction)
    test["solver_check_max_abs_output_diff"] = float(np.max(np.abs(tight_prediction - prediction)))
    test["solver_check_metrics"] = metrics_for(part, y_test, tight_prediction)
    return test


# ============================================================================ runs
def params_path(part, name, lr) -> Path:
    return OUT / "params" / f"{part}_{name}_seed0_lr{lr}.npz"


def run_trained(part, config, prepared, arrays, path) -> None:
    existing = json.loads(path.read_text()) if path.exists() else []
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    for name, variant in config["variants"].items():
        grid = {}
        for lr in config["learning_rate_grid"]:
            row = p3.find_row(existing, kind="lr_selection", model=name, learning_rate=lr)
            if row is not None and params_path(part, name, lr).exists():
                template = make_model(part, variant, config, n_inputs).init(jax.random.PRNGKey(0))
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


def run_reservoir(part, config, prepared, path) -> None:
    existing = json.loads(path.read_text()) if path.exists() else []
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    for cname, rc in config["reservoir"]["configs"].items():
        variant = {"training": "reservoir", **rc}
        for seed in config["reservoir"]["seeds"]:
            if p3.find_row(existing, kind="reservoir", model=cname, seed=seed) is not None:
                continue
            t0 = time.perf_counter()
            model = make_model(part, variant, config, n_inputs)
            params = model.init(jax.random.PRNGKey(seed))
            feats = split_features(part, model, params, prepared)
            predict, y_test, alpha = closed_form_readout(part, feats, prepared, config)
            test = metrics_for(part, y_test, predict(feats["test"]))
            row = {
                "task": part,
                "model": cname,
                "kind": "reservoir",
                "seed": seed,
                "failed": False,
                "n_features": feats["train"].shape[1],
                "alpha": alpha,
                "test": test,
                "wall_time_s": time.perf_counter() - t0,
            }
            p2.append_result(path, row)
            p2.log(f"{part} reservoir {cname} seed{seed}: {test} alpha={alpha}")


# ============================================================================ summary
METRIC = {"static": ("r2", "max"), "sequence": ("nrmse", "min")}
PHASE3_MODELS = ("birn_n4", "birn_n4_disconnected", "birn_n8", "node16", "mlp", "gru4", "gru16")
PHASE3_RESERVOIRS = ("N4", "N8", "N32")


def collect(part: str) -> dict:
    metric, _ = METRIC[part]
    groups = {}

    def add(label, row):
        g = groups.setdefault(label, {"values": [], "times": [], "meta": {}})
        g["values"].append(row["test"][metric])
        if "wall_time_s" in row:
            g["times"].append(row["wall_time_s"])
        for field in ("n_params", "n_states", "learning_rate", "n_features"):
            if field in row:
                g["meta"][field] = row[field]

    p3_path = PHASE3 / f"results_{part}.json"
    for row in json.loads(p3_path.read_text()) if p3_path.exists() else []:
        if "test" not in row:
            continue
        if row["kind"] == "reference":
            add(f"ref: {row['model']}", row)
        elif row["kind"] == "final" and row["model"] in PHASE3_MODELS:
            add(f"phase3: {row['model']}", row)
        elif row["kind"] == "reservoir" and row["model"] in PHASE3_RESERVOIRS:
            add(f"phase3 reservoir: {row['model']}", row)
    path = OUT / f"results_{part}.json"
    for row in json.loads(path.read_text()) if path.exists() else []:
        if row["kind"] == "final":
            add(row["model"], row)
        elif row["kind"] == "reservoir":
            add(f"reservoir: {row['model']}", row)
    out = {}
    for label, g in groups.items():
        values = g["values"]
        out[label] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": len(values),
            "mean_time_s": float(np.mean(g["times"])) if g["times"] else None,
            **g["meta"],
        }
    return out


def compare(groups, a, b, direction) -> dict | None:
    if a not in groups or b not in groups:
        return None
    ga, gb = groups[a], groups[b]
    diff = ga["mean"] - gb["mean"] if direction == "max" else gb["mean"] - ga["mean"]
    margin = ga["sd"] + gb["sd"]
    return {
        "a": a,
        "b": b,
        "difference": diff,
        "margin": margin,
        "clearly_better": bool(diff > margin),
    }


def summarize() -> dict:
    summary = {}
    for part, (_, direction) in METRIC.items():
        groups = collect(part)
        baselines = ["phase3: node16"] + (
            ["phase3: mlp"] if part == "static" else ["phase3: gru4", "phase3: gru16"]
        )
        summary[part] = {
            "groups": groups,
            "readings": {
                "training_fix": compare(groups, "n4_varpro", "phase3: birn_n4", direction),
                "input_fix_adam": compare(
                    groups, "n4_adam_allinputs", "phase3: birn_n4", direction
                ),
                "input_fix_varpro": compare(groups, "n4_varpro_allinputs", "n4_varpro", direction),
                "vs_baselines": {
                    f"{v} vs {b}": compare(groups, v, b, direction)
                    for v in config_variants()
                    for b in baselines
                },
            },
        }
    return summary


def config_variants():
    return list(json.loads((REPO / "configs" / "phase3b_quickfix.json").read_text())["variants"])


def make_figure(summary, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "new": "#257de0",
        "phase3": "#9ec5f0",
        "neural": "#00b894",
        "ode": "#f2a600",
        "ref": "#666666",
        "res": "#f47230",
    }

    def color(label):
        if label.startswith("ref:"):
            return colors["ref"]
        if "node16" in label:
            return colors["ode"]
        if any(k in label for k in ("mlp", "gru")):
            return colors["neural"]
        if "reservoir" in label:
            return colors["res"]
        return colors["phase3"] if label.startswith("phase3") else colors["new"]

    titles = {
        "static": "Friedman #1 — test R² (higher is better)",
        "sequence": "NARMA-10 — test NRMSE (lower is better)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), dpi=150)
    for ax, part in zip(axes, ("static", "sequence"), strict=True):
        groups = summary[part]["groups"]
        _, direction = METRIC[part]
        labels = sorted(groups, key=lambda k: groups[k]["mean"], reverse=(direction == "max"))
        for y, label in enumerate(labels):
            g = groups[label]
            ax.barh(
                y,
                g["mean"],
                xerr=g["sd"] if g["n"] > 1 else None,
                color=color(label),
                alpha=0.85,
                height=0.65,
                error_kw={"elinewidth": 1, "ecolor": "#191919"},
            )
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(titles[part], loc="left", fontsize=10, color="#191919")
        ax.grid(True, axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=7)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for lab, c in (
            ("BIRN quick fixes (this experiment)", colors["new"]),
            ("BIRN Phase 3", colors["phase3"]),
            ("fixed-kinetics reservoirs", colors["res"]),
            ("Neural ODE", colors["ode"]),
            ("MLP / GRU", colors["neural"]),
            ("reference baselines", colors["ref"]),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle(
        "phase3b-quickfix-v1 — mean ± SD over 3 seeds (references: single value)",
        x=0.01,
        ha="left",
        fontsize=11,
        color="#191919",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ============================================================================ driver
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["static", "sequence", "summary"], required=True)
    parser.add_argument("--config", default=str(REPO / "configs" / "phase3b_quickfix.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize()
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(summary, OUT / "phase3b_quickfix.png")
        for part in ("static", "sequence"):
            p2.log(f"{part}: {json.dumps(summary[part]['readings'], indent=1)}")
        return
    part = args.part
    metadata = run_metadata(REPO)
    suffix = "_resume" if args.resume else ""
    write_manifest(
        OUT / f"manifest_{part}{suffix}.json", metadata=metadata, config=config, part=part
    )
    sha, dirty = metadata["git"]["sha"][:10], metadata["git"]["dirty"]
    p2.log(f"start {part} at git {sha} dirty={dirty} resume={args.resume}")
    path = OUT / f"results_{part}.json"
    if path.exists() and not args.resume:
        path.unlink()
    task = config[part]["task"]
    prepared = (p2.static_data if part == "static" else p2.sequence_data)(task, config[part])
    arrays = data_arrays(part, prepared, config)
    run_trained(part, config, prepared, arrays, path)
    run_reservoir(part, config, prepared, path)
    p2.log(f"done {part}")


if __name__ == "__main__":
    main()
