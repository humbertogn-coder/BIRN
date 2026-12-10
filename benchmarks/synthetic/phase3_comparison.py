"""Phase 3 comparison.

Protocol: docs/BENCHMARK_PROTOCOL.md; config: configs/phase3_comparison.json.

Usage (repository root)::

    python benchmarks/synthetic/phase3_comparison.py --part static     # Friedman #1
    python benchmarks/synthetic/phase3_comparison.py --part sequence   # NARMA-10
    python benchmarks/synthetic/phase3_comparison.py --part summary

Each training part runs, in order: reference baselines, the trained comparison (learning-rate
selection on seed 0, then seeds 1-2), the long-budget check, and the fixed-kinetics
(reservoir) screening. Data preparation and reference baselines are imported unchanged from
the Phase 2 pilot script.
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

from birn import CompartmentNetwork, motifs, topology  # noqa: E402
from birn.baselines import (  # noqa: E402
    make_gru,
    make_mlp,
    make_neural_ode_sequence,
    make_neural_ode_static,
)
from birn.metrics import mse, nrmse, r2_score, rmse  # noqa: E402
from birn.network import SequenceReactorModel, StaticReactorModel, count_parameters  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.training import FitResult, TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase3"
SOLVED_FAMILIES = ("birn", "monolithic", "neural_ode")
PARAMS_DIR = OUT / "params"


# ============================================================================ resumability
# The cloud machine can restart during long runs. Every learning-rate-selection run stores its
# best parameters, and every finished run is appended to the results file, so that
# ``--resume`` skips completed work. Resuming never changes what is computed.
def params_path(part: str, name: str, lr: float) -> Path:
    return PARAMS_DIR / f"{part}_{name}_seed0_lr{lr}.npz"


def save_params(path: Path, params) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, *[np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(params)])


def load_params(path: Path, template):
    data = np.load(path)
    leaves = [jnp.asarray(data[f"arr_{i}"]) for i in range(len(data.files))]
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(template), leaves)


def find_row(rows: list, **match):
    for row in rows:
        if all(row.get(k) == v for k, v in match.items()):
            return row
    return None


# ============================================================================ model factory
def edges_for(part: str, name: str, n: int):
    if name == "none" or n == 1:
        return None
    directed = part == "sequence"
    builders = {
        "default": topology.chain if directed else topology.ring,
        "chain": topology.chain,
        "ring": topology.ring,
        "complete": topology.complete,
    }
    return builders[name](n, directed=directed)


def reactor_network(part: str, variant: dict):
    is_open = part == "sequence"
    if variant["family"] == "monolithic":
        reactions = motifs.random_conversion_network(
            variant["n_species"],
            variant["n_conversions"][part],
            variant["n_catalytic"],
            seed=variant["structure_seed"],
        )
        return CompartmentNetwork(reactions, 1, throughflow=is_open), tuple(
            variant["input_species"]
        )
    motif = getattr(motifs, variant.get("motif", "memory_motif"))()
    n = variant["n_compartments"]
    edges = edges_for(part, variant.get("topology", "default"), n)
    kwargs = {"directed_edges": edges} if is_open else {"passive_edges": edges}
    return CompartmentNetwork(motif, n, throughflow=is_open, **kwargs), "A"


def reactor_model(part: str, variant: dict, config: dict, n_inputs: int, solver=None):
    network, inputs = reactor_network(part, variant)
    kwargs = {"input_species": inputs}
    if "input_scale" in variant:
        kwargs["input_scale"] = variant["input_scale"]
    if "rate_range" in variant:
        kwargs["rate_range"] = tuple(variant["rate_range"])
    if solver is not None:
        kwargs["solver"] = solver
    if part == "static":
        return StaticReactorModel(
            network, n_inputs=n_inputs, horizon=config["reactor"]["static_horizon"], **kwargs
        )
    return SequenceReactorModel(
        network, n_inputs=1, interval=config["reactor"]["sequence_interval"], **kwargs
    )


def build(part: str, variant: dict, config: dict, key, n_inputs: int, solver=None):
    """Return ``(params, fn, n_states)``; ``fn`` is ``predict(params, X)`` for static models
    and ``run(params, u) -> outputs`` for sequence models."""
    family = variant["family"]
    if family in ("birn", "monolithic"):
        model = reactor_model(part, variant, config, n_inputs, solver)
        n_states = model.network.n_compartments * model.network.n_species
        if part == "static":
            return model.init(key), model.predict, n_states
        return model.init(key), (lambda p, u: model.apply(p, u)[0]), n_states
    if family == "neural_ode":
        if part == "static":
            params, apply = make_neural_ode_static(
                key,
                n_inputs,
                1,
                variant["state"],
                variant["width"],
                config["reactor"]["static_horizon"],
                solver,
            )
            return params, (lambda p, x: jax.vmap(lambda xi: apply(p, xi))(x)), variant["state"]
        params, apply = make_neural_ode_sequence(
            key,
            1,
            1,
            variant["state"],
            variant["width"],
            config["reactor"]["sequence_interval"],
            solver,
        )
        return params, apply, variant["state"]
    if family == "mlp":
        mlp = config["static"]["mlp"]
        params, apply = make_mlp(key, n_inputs, 1, width=mlp["width"], depth=mlp["depth"])
        return params, (lambda p, x: jax.vmap(lambda xi: apply(p, xi))(x)), mlp["width"]
    if family == "gru":
        params, apply = make_gru(key, 1, 1, variant["hidden"])
        return params, apply, variant["hidden"]
    raise ValueError(f"Unknown family {family!r}")


# ============================================================================ training
def training_config(section: dict, config: dict, lr: float, seed: int, steps: int):
    return TrainingConfig(
        steps=steps,
        learning_rate=lr,
        batch_size=section["batch_size"],
        eval_every=section["eval_every"],
        clip_norm=config["training"]["clip_norm"],
        weight_decay=config["training"]["weight_decay"],
        seed=seed,
    )


def train(part, variant, seed, lr, prepared, config, steps):
    section = config[part]
    if part == "static":
        (x_tr, y_tr), (x_va, y_va), _ = (prepared["splits"][s] for s in ("train", "val", "test"))
        mean, std = prepared["target_scale"]
        params, predict, n_states = build(
            part, variant, config, jax.random.PRNGKey(seed), x_tr.shape[1]
        )
        x_tr, x_va = jnp.asarray(x_tr), jnp.asarray(x_va)
        y_tr_n, y_va_n = jnp.asarray((y_tr - mean) / std), jnp.asarray((y_va - mean) / std)
        result = fit(
            lambda p, b: mse(b[1], predict(p, b[0])),
            params,
            (x_tr, y_tr_n),
            training_config(section, config, lr, seed, steps),
            validation_fn=lambda p: mse(y_va_n, predict(p, x_va)),
        )
        return result, n_states, count_parameters(params)
    params, run, n_states = build(part, variant, config, jax.random.PRNGKey(seed), 1)
    wash, eval_wash = section["window_washout"], section["eval_washout"]
    mean, std = prepared["scale"]
    u_va, y_va, _ = prepared["splits"]["val"]
    u_va, y_va_n = jnp.asarray(u_va), jnp.asarray((y_va - mean) / std)
    windows = tuple(map(jnp.asarray, prepared["windows"]))

    def loss(p, batch):
        out = jax.vmap(lambda u: run(p, u))(batch[0])
        return jnp.mean((out[:, wash:] - batch[1][:, wash:]) ** 2)

    result = fit(
        loss,
        params,
        windows,
        training_config(section, config, lr, seed, steps),
        validation_fn=lambda p: nrmse(y_va_n[eval_wash:], run(p, u_va)[eval_wash:]),
    )
    return result, n_states, count_parameters(params)


def transplant(template, params):
    """Put the leaves of ``params`` into the tree structure of ``template``.

    Needed for the solver check of Equinox models, whose solver is static tree metadata.
    """
    return jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(template), jax.tree_util.tree_leaves(params)
    )


def evaluate(part, variant, result, prepared, config) -> dict:
    task = config[part]["task"]
    check = p2.check_solver(config)
    if part == "static":
        x_te, y_te = prepared["splits"]["test"]
        scale = prepared["target_scale"]
        _, predict, _ = build(part, variant, config, jax.random.PRNGKey(0), x_te.shape[1])
        output = predict(result.params, jnp.asarray(x_te))
        metrics = p2.static_metrics(task, y_te, output, scale)
        if variant["family"] in SOLVED_FAMILIES:
            template, tight, _ = build(
                part, variant, config, jax.random.PRNGKey(0), x_te.shape[1], check
            )
            tight_out = tight(transplant(template, result.params), jnp.asarray(x_te))
            metrics["solver_check_max_abs_output_diff"] = float(
                jnp.max(jnp.abs(tight_out - output))
            )
            metrics["solver_check_metrics"] = p2.static_metrics(task, y_te, tight_out, scale)
        return metrics
    eval_wash = config["sequence"]["eval_washout"]
    mean, std = prepared["scale"]
    u_te, y_te, _ = prepared["splits"]["test"]
    _, run, _ = build(part, variant, config, jax.random.PRNGKey(0), 1)
    output = run(result.params, jnp.asarray(u_te)) * std + mean
    metrics = {"nrmse": float(nrmse(y_te[eval_wash:], output[eval_wash:]))}
    if variant["family"] in SOLVED_FAMILIES:
        template, tight_run, _ = build(part, variant, config, jax.random.PRNGKey(0), 1, check)
        tight = tight_run(transplant(template, result.params), jnp.asarray(u_te)) * std + mean
        metrics["solver_check_max_abs_output_diff"] = float(
            jnp.max(jnp.abs(tight[eval_wash:] - output[eval_wash:]))
        )
        metrics["solver_check_metrics"] = {
            "nrmse": float(nrmse(y_te[eval_wash:], tight[eval_wash:]))
        }
    return metrics


def record(kind, part, name, seed, lr, result, n_states, n_params, test=None) -> dict:
    row = {
        "task": part,
        "model": name,
        "kind": kind,
        "seed": seed,
        "learning_rate": lr,
        "n_states": n_states,
        "n_params": n_params,
        "best_validation": result.best_validation,
        "best_step": result.best_step,
        "failed": result.failed,
        "wall_time_s": result.wall_time_s,
        "compile_time_s": result.compile_time_s,
    }
    if test is not None:
        row["test"] = test
        row["history"] = result.history
    return row


def run_trained(part, config, prepared, path) -> dict:
    section = config[part]
    existing = json.loads(path.read_text()) if path.exists() else []
    n_inputs = prepared["splits"]["train"][0].shape[1] if part == "static" else 1
    selected = {}
    for name, variant in config["variants"].items():
        if variant.get("only") not in (None, part):
            continue
        grid = {}
        for lr in config["learning_rate_grid"]:
            row = find_row(existing, kind="lr_selection", model=name, learning_rate=lr)
            if row is not None and params_path(part, name, lr).exists():
                template, _, _ = build(part, variant, config, jax.random.PRNGKey(0), n_inputs)
                result = FitResult(
                    params=load_params(params_path(part, name, lr), template),
                    best_step=row["best_step"],
                    best_validation=row["best_validation"],
                    history=row.get("history", {}),
                    failed=row["failed"],
                    wall_time_s=row["wall_time_s"],
                    compile_time_s=row["compile_time_s"],
                )
                grid[lr] = (result, row["n_states"], row["n_params"])
                p2.log(f"{part} {name} seed0 lr={lr}: resumed from saved parameters")
                continue
            result, n_states, n_params = train(
                part, variant, 0, lr, prepared, config, section["steps"]
            )
            grid[lr] = (result, n_states, n_params)
            save_params(params_path(part, name, lr), result.params)
            row = record("lr_selection", part, name, 0, lr, result, n_states, n_params)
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
        selected[name] = best_lr
        for seed in config["seeds"]:
            if find_row(existing, kind="final", model=name, seed=seed) is not None:
                continue
            if seed == 0:
                result, n_states, n_params = grid[best_lr]
            else:
                result, n_states, n_params = train(
                    part, variant, seed, best_lr, prepared, config, section["steps"]
                )
            test = evaluate(part, variant, result, prepared, config)
            p2.append_result(
                path, record("final", part, name, seed, best_lr, result, n_states, n_params, test)
            )
            p2.log(
                f"{part} {name} seed{seed} lr={best_lr}: test={test} t={result.wall_time_s:.0f}s"
            )
    return selected


def run_long_budget(part, config, prepared, path, selected) -> None:
    factor = config["long_budget"]["steps_factor"]
    steps = factor * config[part]["steps"]
    for name in config["long_budget"]["variants"]:
        if name not in selected:
            continue
        variant = config["variants"][name]
        existing = json.loads(path.read_text()) if path.exists() else []
        for seed in config["seeds"]:
            if find_row(existing, kind="long_budget", model=name, seed=seed) is not None:
                continue
            result, n_states, n_params = train(
                part, variant, seed, selected[name], prepared, config, steps
            )
            test = evaluate(part, variant, result, prepared, config)
            row = record(
                "long_budget", part, name, seed, selected[name], result, n_states, n_params, test
            )
            row["steps"] = steps
            p2.append_result(path, row)
            p2.log(
                f"{part} {name} LONG x{factor} seed{seed}: test={test} t={result.wall_time_s:.0f}s"
            )


# ============================================================================ reservoir screening
def run_reservoir(part, config, prepared, path) -> None:
    cfg = config["reservoir"]
    existing = json.loads(path.read_text()) if path.exists() else []
    for cname, rc in cfg["configs"].items():
        variant = {"family": "birn", **rc}
        for seed in cfg["seeds"]:
            if find_row(existing, kind="reservoir", model=cname, seed=seed) is not None:
                continue
            t0 = time.perf_counter()
            if part == "static":
                splits = prepared["splits"]
                model = reactor_model(part, variant, config, splits["train"][0].shape[1])
                params = model.init(jax.random.PRNGKey(seed))
                feature_fn = jax.jit(
                    jax.vmap(lambda x, m=model, p=params: m.final_concentrations(p, x).reshape(-1))
                )
                feats = {
                    s: np.asarray(feature_fn(jnp.asarray(splits[s][0])))
                    for s in ("train", "val", "test")
                }
                targets = {s: splits[s][1] for s in ("train", "val", "test")}
                rows = {s: slice(None) for s in feats}
            else:
                eval_wash = config["sequence"]["eval_washout"]
                model = reactor_model(part, variant, config, 1)
                params = model.init(jax.random.PRNGKey(seed))
                feature_fn = jax.jit(
                    lambda u, m=model, p=params: m.apply(p, u)[1].reshape(u.shape[0], -1)
                )
                feats = {
                    s: np.asarray(feature_fn(jnp.asarray(prepared["splits"][s][0])))
                    for s in ("train", "val", "test")
                }
                targets = {s: prepared["splits"][s][1] for s in ("train", "val", "test")}
                rows = {s: slice(eval_wash, None) for s in feats}
            n_features = feats["train"].shape[1]
            if not all(np.all(np.isfinite(f)) for f in feats.values()):
                p2.append_result(
                    path,
                    {
                        "task": part,
                        "model": cname,
                        "kind": "reservoir",
                        "seed": seed,
                        "failed": True,
                        "n_features": n_features,
                    },
                )
                p2.log(f"{part} reservoir {cname} seed{seed}: non-finite features")
                continue
            scaler = StandardScaler().fit(feats["train"][rows["train"]])
            z = {s: scaler.transform(feats[s][rows[s]]) for s in feats}
            y = {s: targets[s][rows[s]] for s in feats}
            best = None
            for alpha in cfg["ridge_alpha_grid"]:
                reg = Ridge(alpha=alpha).fit(z["train"], y["train"])
                val_pred = reg.predict(z["val"]).reshape(y["val"].shape)
                val = float(mse(y["val"], val_pred))
                if best is None or val < best[0]:
                    best = (val, alpha, reg)
            pred = best[2].predict(z["test"]).reshape(y["test"].shape)
            if part == "static":
                test = {
                    "rmse": float(rmse(y["test"], pred)),
                    "r2": float(r2_score(y["test"], pred)),
                }
            else:
                test = {"nrmse": float(nrmse(y["test"], pred))}
            row = {
                "task": part,
                "model": cname,
                "kind": "reservoir",
                "seed": seed,
                "failed": False,
                "n_features": n_features,
                "alpha": best[1],
                "test": test,
                "wall_time_s": time.perf_counter() - t0,
            }
            p2.append_result(path, row)
            elapsed = row["wall_time_s"]
            p2.log(f"{part} reservoir {cname} seed{seed}: {test} alpha={best[1]} t={elapsed:.0f}s")


# ============================================================================ summary
METRIC = {"static": ("r2", "max"), "sequence": ("nrmse", "min")}


def _stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"mean": None, "sd": None, "n": 0}
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(np.mean(values)), "sd": sd, "n": len(values)}


def summarize() -> dict:
    summary = {}
    for part in ("static", "sequence"):
        path = OUT / f"results_{part}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        metric, _ = METRIC[part]
        groups = {}
        for r in rows:
            if r["kind"] == "lr_selection":
                continue
            key = (r["kind"], r["model"])
            g = groups.setdefault(key, {"values": [], "times": [], "failed": 0, "meta": {}})
            g["values"].append(
                r.get("test", {}).get(metric) if not r.get("failed") or "test" in r else None
            )
            g["failed"] += int(bool(r.get("failed")))
            if "wall_time_s" in r:
                g["times"].append(r["wall_time_s"])
            for field in ("n_params", "n_states", "learning_rate", "n_features", "steps"):
                if field in r:
                    g["meta"][field] = r[field]
        summary[part] = {
            "metric": metric,
            "groups": {
                f"{kind}:{model}": {
                    **_stats(g["values"]),
                    "failed_runs": g["failed"],
                    "mean_time_s": float(np.mean(g["times"])) if g["times"] else None,
                    **g["meta"],
                }
                for (kind, model), g in groups.items()
            },
        }
    summary["readings"] = readings(summary)
    return summary


def readings(summary) -> dict:
    out = {}
    for part, (_, direction) in METRIC.items():
        if part not in summary:
            continue
        g = summary[part]["groups"]

        def better(a, b, g=g, direction=direction):
            ga, gb = g.get(f"final:{a}") or g.get(a), g.get(f"final:{b}") or g.get(b)
            if not ga or not gb or ga["mean"] is None or gb["mean"] is None:
                return None
            margin = (ga["sd"] or 0.0) + (gb["sd"] or 0.0)
            diff = ga["mean"] - gb["mean"] if direction == "max" else gb["mean"] - ga["mean"]
            return {"difference": diff, "margin": margin, "clearly_better": bool(diff > margin)}

        long_key = "long_budget:birn_n4"
        long_vs_short = None
        if long_key in g and "final:birn_n4" in g:
            long_vs_short = better(long_key, "final:birn_n4")
        out[part] = {
            "birn_n4_vs_mono16": better("birn_n4", "mono16"),
            "birn_n4_vs_disconnected": better("birn_n4", "birn_n4_disconnected"),
            "birn_n4_vs_n1": better("birn_n4", "birn_n1"),
            "birn_n8_vs_n4": better("birn_n8", "birn_n4"),
            "scale4_vs_n4": better("birn_n4_scale4", "birn_n4"),
            "long_budget_vs_n4": long_vs_short,
            "birn_n4_vs_node16": better("birn_n4", "node16"),
        }
    return out


COLORS = {
    "birn": "#257de0",
    "monolithic": "#f47230",
    "neural": "#00b894",
    "neural_ode": "#f2a600",
    "reference": "#666666",
}


def family_of(model: str, kind: str) -> str:
    if kind == "reservoir":
        return "monolithic" if "linear" in model else "birn"
    if model.startswith("birn"):
        return "birn"
    return {
        "mono16": "monolithic",
        "node16": "neural_ode",
        "mlp": "neural",
        "gru4": "neural",
        "gru16": "neural",
    }.get(model, "reference")


def make_figure(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {
        ("static", "trained"): "(a) Friedman #1, trained models — test R² (higher is better)",
        ("sequence", "trained"): "(b) NARMA-10, trained models — test NRMSE (lower is better)",
        ("static", "reservoir"): "(c) Friedman #1, fixed kinetics + ridge readout — R²",
        ("sequence", "reservoir"): "(d) NARMA-10, fixed kinetics + ridge readout — NRMSE",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    for col, part in enumerate(("static", "sequence")):
        path_part = OUT / f"results_{part}.json"
        rows = json.loads(path_part.read_text()) if path_part.exists() else []
        metric, _ = METRIC[part]
        for row_i, mode in enumerate(("trained", "reservoir")):
            ax = axes[row_i, col]
            kinds = ("final", "long_budget", "reference") if mode == "trained" else ("reservoir",)
            labels, values, fams = [], [], []
            for r in rows:
                if r["kind"] not in kinds or "test" not in r:
                    continue
                label = r["model"] + (" (2x steps)" if r["kind"] == "long_budget" else "")
                if r["kind"] == "reference":
                    label = f"ref: {r['model']}"
                if label not in labels:
                    labels.append(label)
                    values.append([])
                    fams.append(family_of(r["model"], r["kind"]))
                values[labels.index(label)].append(r["test"][metric])
            for y, (vals, fam) in enumerate(zip(values, fams, strict=True)):
                ax.barh(y, np.mean(vals), color=COLORS[fam], alpha=0.25, height=0.6)
                ax.plot(vals, [y] * len(vals), "o", color=COLORS[fam], ms=5)
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            ax.invert_yaxis()
            ax.set_title(titles[(part, mode)], loc="left", fontsize=9, color="#191919")
            ax.grid(True, axis="x", color="#e6e6e6")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors="#666666", labelsize=7)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=lab)
        for lab, c in (
            ("BIRN (memory motif)", COLORS["birn"]),
            ("monolithic CRN / linear motif", COLORS["monolithic"]),
            ("Neural ODE", COLORS["neural_ode"]),
            ("MLP / GRU", COLORS["neural"]),
            ("reference baselines", COLORS["reference"]),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(
        "phase3-comparison-v1 (dots = seeds, bars = mean)",
        x=0.01,
        ha="left",
        fontsize=11,
        color="#191919",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ============================================================================ driver
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["static", "sequence", "summary"], required=True)
    parser.add_argument("--config", default=str(REPO / "configs" / "phase3_comparison.json"))
    parser.add_argument("--skip", nargs="*", default=[], choices=["trained", "long", "reservoir"])
    parser.add_argument("--resume", action="store_true", help="keep results and skip finished runs")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "summary":
        summary = summarize()
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(OUT / "phase3_comparison.png")
        p2.log(json.dumps(summary["readings"], indent=1))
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
    existing = json.loads(path.read_text()) if path.exists() else []
    task = config[part]["task"]
    if part == "static":
        prepared = p2.static_data(task, config["static"])
        references = p2.static_reference_baselines(task, prepared, config)
    else:
        prepared = p2.sequence_data(task, config["sequence"])
        references = p2.sequence_reference_baselines(task, prepared, config)
    for row in references:
        row["task"] = part
        if find_row(existing, kind="reference", model=row["model"]) is not None:
            continue
        p2.append_result(path, row)
        p2.log(f"{part} reference {row['model']}: {row['test']}")
    selected = {}
    if "trained" not in args.skip:
        selected = run_trained(part, config, prepared, path)
    if "long" not in args.skip:
        run_long_budget(part, config, prepared, path, selected)
    if "reservoir" not in args.skip:
        run_reservoir(part, config, prepared, path)
    p2.log(f"done {part}")


if __name__ == "__main__":
    main()
