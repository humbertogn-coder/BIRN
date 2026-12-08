"""Phase 2 pilot benchmark (protocol: docs/BENCHMARK_PROTOCOL.md).

Usage (repository root)::

    python benchmarks/synthetic/phase2_pilot.py --part static
    python benchmarks/synthetic/phase2_pilot.py --part sequence
    python benchmarks/synthetic/phase2_pilot.py --part summary

The static and sequence parts are independent and can run in parallel. Results are
appended run by run to ``artifacts/phase2/results_<part>.json``.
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
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

from birn import CompartmentNetwork, SolverConfig, motifs, topology  # noqa: E402
from birn.baselines import lagged_inputs, make_gru, make_mlp  # noqa: E402
from birn.metrics import (  # noqa: E402
    accuracy_from_logits,
    binary_cross_entropy_with_logits,
    mse,
    nrmse,
    r2_score,
    rmse,
)
from birn.network import SequenceReactorModel, StaticReactorModel, count_parameters  # noqa: E402
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.tasks import delay_task, friedman1, narma10, xor_checkerboard  # noqa: E402
from birn.training import TrainingConfig, fit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "phase2"
MOTIFS = {"birn": motifs.memory_motif, "birn_linear": motifs.memory_motif_linear}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def append_result(path: Path, record: dict) -> None:
    records = json.loads(path.read_text()) if path.exists() else []
    records.append(record)
    path.write_text(json.dumps(records, indent=1, default=float) + "\n")


def check_solver(config: dict) -> SolverConfig:
    c = config["reactor"]["check_solver"]
    return SolverConfig(c["method"], rtol=c["rtol"], atol=c["atol"], max_steps=c["max_steps"])


# ============================================================================ static tasks
def static_data(task: str, cfg: dict) -> dict:
    generator = {"xor": xor_checkerboard, "friedman1": friedman1}[task]
    seeds = cfg["data_seeds"][task]
    data = {s: generator(cfg[f"n_{s}"], seed=seeds[s]) for s in ("train", "val", "test")}
    y_train = data["train"][1]
    scale = (0.0, 1.0) if task == "xor" else (float(y_train.mean()), float(y_train.std()))
    return {"splits": data, "target_scale": scale}


def static_model(name: str, n_inputs: int, config: dict, key, solver=None):
    if name in MOTIFS:
        n = config["reactor"]["n_compartments"]
        network = CompartmentNetwork(MOTIFS[name](), n, passive_edges=topology.ring(n))
        kwargs = {"solver": solver} if solver is not None else {}
        model = StaticReactorModel(
            network, n_inputs=n_inputs, horizon=config["reactor"]["static_horizon"], **kwargs
        )
        return model.init(key), model.predict
    mlp = config["static"]["mlp"]
    params, apply = make_mlp(key, n_inputs, 1, width=mlp["width"], depth=mlp["depth"])
    return params, lambda p, x: jax.vmap(lambda xi: apply(p, xi))(x)


def static_loss(task: str):
    if task == "xor":
        return binary_cross_entropy_with_logits
    return mse


def static_metrics(task: str, y_true: np.ndarray, output: jax.Array, scale) -> dict:
    if task == "xor":
        return {
            "accuracy": float(accuracy_from_logits(y_true, output)),
            "bce": float(binary_cross_entropy_with_logits(y_true, output)),
        }
    prediction = output * scale[1] + scale[0]
    return {"rmse": float(rmse(y_true, prediction)), "r2": float(r2_score(y_true, prediction))}


def train_static(task, name, seed, lr, prepared, config):
    cfg = config["static"]
    (x_tr, y_tr), (x_va, y_va), _ = (prepared["splits"][s] for s in ("train", "val", "test"))
    mean, std = prepared["target_scale"]
    y_tr_n, y_va_n = (y_tr - mean) / std, (y_va - mean) / std
    params, predict = static_model(name, x_tr.shape[1], config, jax.random.PRNGKey(seed))
    loss_on = static_loss(task)
    x_tr, y_tr_n, x_va, y_va_n = map(jnp.asarray, (x_tr, y_tr_n, x_va, y_va_n))
    result = fit(
        lambda p, b: loss_on(b[1], predict(p, b[0])),
        params,
        (x_tr, y_tr_n),
        TrainingConfig(
            steps=cfg["steps"],
            learning_rate=lr,
            batch_size=cfg["batch_size"],
            eval_every=cfg["eval_every"],
            clip_norm=config["training"]["clip_norm"],
            weight_decay=config["training"]["weight_decay"],
            seed=seed,
        ),
        validation_fn=lambda p: loss_on(y_va_n, predict(p, x_va)),
    )
    return result, predict, count_parameters(params)


def evaluate_static(task, name, result, predict, prepared, config) -> dict:
    x_te, y_te = prepared["splits"]["test"]
    scale = prepared["target_scale"]
    output = predict(result.params, jnp.asarray(x_te))
    metrics = static_metrics(task, y_te, output, scale)
    if name in MOTIFS:  # same parameters, much tighter solver
        _, tight_predict = static_model(
            name, x_te.shape[1], config, jax.random.PRNGKey(0), solver=check_solver(config)
        )
        tight = tight_predict(result.params, jnp.asarray(x_te))
        metrics["solver_check_max_abs_output_diff"] = float(jnp.max(jnp.abs(tight - output)))
        metrics["solver_check_metrics"] = static_metrics(task, y_te, tight, scale)
    return metrics


def static_reference_baselines(task, prepared, config) -> list[dict]:
    (x_tr, y_tr), _, (x_te, y_te) = (prepared["splits"][s] for s in ("train", "val", "test"))
    rows = []
    if task == "xor":
        majority = float(np.round(y_tr.mean()))
        rows.append(("majority", {"accuracy": float(np.mean(y_te == majority))}))
        clf = LogisticRegression(C=config["static"]["logistic_C"]).fit(x_tr, y_tr[:, 0])
        rows.append(("logistic", {"accuracy": float(clf.score(x_te, y_te[:, 0]))}))
    else:
        mean_pred = np.full_like(y_te, y_tr.mean())
        rows.append(
            ("mean", {"rmse": float(rmse(y_te, mean_pred)), "r2": float(r2_score(y_te, mean_pred))})
        )
        reg = Ridge(alpha=config["static"]["ridge_alpha"]).fit(x_tr, y_tr)
        pred = reg.predict(x_te).reshape(y_te.shape)  # sklearn may return (n,) (D-0022)
        rows.append(("ridge", {"rmse": float(rmse(y_te, pred)), "r2": float(r2_score(y_te, pred))}))
    return [{"task": task, "model": m, "kind": "reference", "test": t} for m, t in rows]


# ============================================================================ sequence tasks
def sequence_data(task: str, cfg: dict) -> dict:
    seeds = cfg["data_seeds"][task]

    def generate(length, seed):
        if task == "delay":
            return delay_task(length, cfg["delay"], seed)
        return narma10(length, seed)

    splits = {s: generate(cfg[f"{s}_length"], seeds[s]) for s in ("train", "val", "test")}
    u_tr, y_tr, warmup = splits["train"]
    mean, std = float(y_tr[warmup:].mean()), float(y_tr[warmup:].std())
    window, stride = cfg["window"], cfg["window_stride"]
    starts = np.arange(0, u_tr.shape[0] - window + 1, stride)
    windows_u = np.stack([u_tr[s : s + window] for s in starts])
    windows_y = np.stack([(y_tr[s : s + window] - mean) / std for s in starts])
    return {"splits": splits, "scale": (mean, std), "windows": (windows_u, windows_y)}


def sequence_model(name: str, config: dict, key, solver=None):
    if name in MOTIFS:
        n = config["reactor"]["n_compartments"]
        network = CompartmentNetwork(
            MOTIFS[name](), n, directed_edges=topology.chain(n, directed=True), throughflow=True
        )
        kwargs = {"solver": solver} if solver is not None else {}
        model = SequenceReactorModel(
            network, n_inputs=1, interval=config["reactor"]["sequence_interval"], **kwargs
        )
        return model.init(key), lambda p, u: model.apply(p, u)[0]
    hidden = {"gru4": 4, "gru16": 16}[name]
    return make_gru(key, 1, 1, hidden)


def train_sequence(task, name, seed, lr, prepared, config):
    cfg = config["sequence"]
    params, run = sequence_model(name, config, jax.random.PRNGKey(seed))
    wash, eval_wash = cfg["window_washout"], cfg["eval_washout"]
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
        TrainingConfig(
            steps=cfg["steps"],
            learning_rate=lr,
            batch_size=cfg["batch_size"],
            eval_every=cfg["eval_every"],
            clip_norm=config["training"]["clip_norm"],
            weight_decay=config["training"]["weight_decay"],
            seed=seed,
        ),
        validation_fn=lambda p: nrmse(y_va_n[eval_wash:], run(p, u_va)[eval_wash:]),
    )
    return result, run, count_parameters(params)


def evaluate_sequence(name, result, run, prepared, config) -> dict:
    eval_wash = config["sequence"]["eval_washout"]
    mean, std = prepared["scale"]
    u_te, y_te, _ = prepared["splits"]["test"]
    output = run(result.params, jnp.asarray(u_te)) * std + mean
    metrics = {"nrmse": float(nrmse(y_te[eval_wash:], output[eval_wash:]))}
    if name in MOTIFS:
        _, tight_run = sequence_model(
            name, config, jax.random.PRNGKey(0), solver=check_solver(config)
        )
        tight = tight_run(result.params, jnp.asarray(u_te)) * std + mean
        metrics["solver_check_max_abs_output_diff"] = float(
            jnp.max(jnp.abs(tight[eval_wash:] - output[eval_wash:]))
        )
        metrics["solver_check_metrics"] = {
            "nrmse": float(nrmse(y_te[eval_wash:], tight[eval_wash:]))
        }
    return metrics


def sequence_reference_baselines(task, prepared, config) -> list[dict]:
    cfg = config["sequence"]
    eval_wash, lags = cfg["eval_washout"], cfg["ridge_lags"]
    (u_tr, y_tr, warm), _, (u_te, y_te, _) = (
        prepared["splits"][s] for s in ("train", "val", "test")
    )
    rows = [("mean", np.full_like(y_te, y_tr[warm:].mean()))]
    previous = np.concatenate([np.full((1, 1), y_tr[warm:].mean()), y_te[:-1]])
    rows.append(("previous_target_uses_past_labels", previous))
    if task == "delay":
        rows.append(("input_persistence", u_te.copy()))
    start = max(warm, lags)
    reg = Ridge(alpha=cfg["ridge_alpha"]).fit(lagged_inputs(u_tr, lags)[start:], y_tr[start:])
    ridge_pred = reg.predict(lagged_inputs(u_te, lags)).reshape(y_te.shape)  # D-0022
    rows.append((f"ridge_lags{lags}", ridge_pred))
    return [
        {
            "task": task,
            "model": m,
            "kind": "reference",
            "test": {"nrmse": float(nrmse(y_te[eval_wash:], pred[eval_wash:]))},
        }
        for m, pred in rows
    ]


# ============================================================================ driver
def run_part(part: str, config: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / f"results_{part}.json"
    if results_path.exists():
        results_path.unlink()
    section = config[part]
    prepare = static_data if part == "static" else sequence_data
    train = train_static if part == "static" else train_sequence
    for task in section["tasks"]:
        prepared = prepare(task, section)
        references = (
            static_reference_baselines(task, prepared, config)
            if part == "static"
            else sequence_reference_baselines(task, prepared, config)
        )
        for row in references:
            append_result(results_path, row)
            log(f"{task} {row['model']}: {row['test']}")
        for name in section["models"]:
            grid = {}
            for lr in config["learning_rate_grid"]:
                result, fn, n_params = train(task, name, 0, lr, prepared, config)
                grid[lr] = (result, fn, n_params)
                log(
                    f"{task} {name} seed0 lr={lr}: val={result.best_validation:.4g} "
                    f"step={result.best_step} failed={result.failed} t={result.wall_time_s:.0f}s"
                )
                append_result(
                    results_path,
                    {
                        "task": task,
                        "model": name,
                        "kind": "lr_selection",
                        "seed": 0,
                        "learning_rate": lr,
                        "best_validation": result.best_validation,
                        "best_step": result.best_step,
                        "failed": result.failed,
                        "wall_time_s": result.wall_time_s,
                        "compile_time_s": result.compile_time_s,
                        "n_params": n_params,
                    },
                )
            finite = {lr: r for lr, r in grid.items() if np.isfinite(r[0].best_validation)}
            if not finite:
                log(f"{task} {name}: every learning rate failed")
                continue
            best_lr = min(finite, key=lambda lr: finite[lr][0].best_validation)
            for seed in config["seeds"]:
                if seed == 0:
                    result, fn, n_params = grid[best_lr]
                else:
                    result, fn, n_params = train(task, name, seed, best_lr, prepared, config)
                if part == "static":
                    test = evaluate_static(task, name, result, fn, prepared, config)
                else:
                    test = evaluate_sequence(name, result, fn, prepared, config)
                record = {
                    "task": task,
                    "model": name,
                    "kind": "final",
                    "seed": seed,
                    "learning_rate": best_lr,
                    "n_params": n_params,
                    "best_validation": result.best_validation,
                    "best_step": result.best_step,
                    "failed": result.failed,
                    "wall_time_s": result.wall_time_s,
                    "compile_time_s": result.compile_time_s,
                    "test": test,
                    "history": result.history,
                }
                append_result(results_path, record)
                elapsed = result.wall_time_s
                log(f"{task} {name} seed{seed} lr={best_lr}: test={test} t={elapsed:.0f}s")


def run_references(config: dict) -> None:
    """Recompute only the non-trained reference baselines (cheap, deterministic)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results_references.json"
    if path.exists():
        path.unlink()
    for task in config["static"]["tasks"]:
        for row in static_reference_baselines(task, static_data(task, config["static"]), config):
            append_result(path, row)
            log(f"{task} {row['model']}: {row['test']}")
    for task in config["sequence"]["tasks"]:
        prepared = sequence_data(task, config["sequence"])
        for row in sequence_reference_baselines(task, prepared, config):
            append_result(path, row)
            log(f"{task} {row['model']}: {row['test']}")


PRIMARY = {
    "xor": ("accuracy", "max"),
    "friedman1": ("r2", "max"),
    "delay": ("nrmse", "min"),
    "narma10": ("nrmse", "min"),
}
TRIVIAL = {"xor": "majority", "friedman1": "mean", "delay": "mean", "narma10": "mean"}


def summarize(config: dict) -> dict:
    records = []
    references = OUT / "results_references.json"
    for part in ("static", "sequence"):
        path = OUT / f"results_{part}.json"
        if path.exists():
            rows = json.loads(path.read_text())
            # Reference rows written by the training parts are superseded (D-0022).
            records += [r for r in rows if not (references.exists() and r["kind"] == "reference")]
    if references.exists():
        records += json.loads(references.read_text())
    summary = {}
    for task, (metric, _) in PRIMARY.items():
        rows = {}
        for r in records:
            if r["task"] != task or r["kind"] == "lr_selection":
                continue
            entry = rows.setdefault(
                r["model"],
                {
                    "values": [],
                    "n_params": r.get("n_params"),
                    "times": [],
                    "failed": 0,
                    "lr": r.get("learning_rate"),
                },
            )
            entry["values"].append(r["test"][metric])
            if r["kind"] == "final":
                entry["times"].append(r["wall_time_s"])
                entry["failed"] += int(r["failed"])
        summary[task] = {
            "metric": metric,
            "models": {
                m: {
                    "mean": float(np.mean(e["values"])),
                    "sd": float(np.std(e["values"], ddof=1)) if len(e["values"]) > 1 else 0.0,
                    "n": len(e["values"]),
                    "n_params": e["n_params"],
                    "learning_rate": e["lr"],
                    "mean_train_time_s": float(np.mean(e["times"])) if e["times"] else None,
                    "failed_runs": e["failed"],
                }
                for m, e in rows.items()
            },
        }
    gate = {}
    for task, (_, direction) in PRIMARY.items():
        models = summary[task]["models"]
        if "birn" not in models or TRIVIAL[task] not in models:
            gate[task] = None
            continue
        birn, trivial = models["birn"]["mean"], models[TRIVIAL[task]]["mean"]
        gate[task] = bool(birn > trivial) if direction == "max" else bool(birn < trivial)
    static_ok = any(gate.get(t) for t in ("xor", "friedman1"))
    temporal_ok = any(gate.get(t) for t in ("delay", "narma10"))
    summary["gate"] = {"per_task": gate, "passed": bool(static_ok and temporal_ok)}
    return summary


FAMILY_COLORS = {
    "birn": "#257de0",
    "birn_linear": "#f47230",
    "neural": "#00b894",
    "reference": "#666666",
}
LABELS = {
    "birn": "BIRN",
    "birn_linear": "BIRN-Linear",
    "mlp": "MLP-16",
    "gru4": "GRU-4",
    "gru16": "GRU-16",
    "majority": "majority class",
    "logistic": "logistic regr.",
    "mean": "mean predictor",
    "ridge": "ridge",
    "ridge_lags10": "ridge, 10 lags",
    "input_persistence": "input persistence",
    "previous_target_uses_past_labels": "previous target*",
}


def make_figure(path: Path) -> None:
    """Per-task test metric: one dot per seed, bar = mean (references: single value)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = []
    for name in ("results_static.json", "results_sequence.json", "results_references.json"):
        if (OUT / name).exists():
            records += json.loads((OUT / name).read_text())
    has_refs = (OUT / "results_references.json").exists()
    titles = {
        "xor": "XOR checkerboard — accuracy (higher is better)",
        "friedman1": "Friedman #1 — R² (higher is better)",
        "delay": "Delay-3 — NRMSE (lower is better)",
        "narma10": "NARMA-10 — NRMSE (lower is better)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)
    for ax, (task, (metric, _)) in zip(axes.ravel(), PRIMARY.items(), strict=True):
        rows = [r for r in records if r["task"] == task and r["kind"] in ("final", "reference")]
        if has_refs:
            rows = [
                r
                for r in rows
                if r["kind"] == "final"
                or r in json.loads((OUT / "results_references.json").read_text())
            ]
        models = []
        for r in rows:
            if r["model"] not in models:
                models.append(r["model"])
        order = sorted(models, key=lambda m: (m in MOTIFS, m not in ("mlp", "gru4", "gru16"), m))
        for y, model in enumerate(order):
            values = [r["test"][metric] for r in rows if r["model"] == model]
            family = (
                model
                if model in MOTIFS
                else ("neural" if model in ("mlp", "gru4", "gru16") else "reference")
            )
            color = FAMILY_COLORS[family]
            ax.barh(y, np.mean(values), color=color, alpha=0.25, height=0.6)
            ax.plot(values, [y] * len(values), "o", color=color, ms=6)
        ax.set_yticks(range(len(order)), [LABELS.get(m, m) for m in order], fontsize=8)
        ax.set_title(titles[task], loc="left", fontsize=9, color="#191919")
        ax.grid(True, axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=lab)
        for lab, c in (
            ("BIRN (memory motif)", FAMILY_COLORS["birn"]),
            ("BIRN-Linear (ablation)", FAMILY_COLORS["birn_linear"]),
            ("neural baselines", FAMILY_COLORS["neural"]),
            ("reference baselines", FAMILY_COLORS["reference"]),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        "phase2-pilot-v1: test metrics (dots = seeds, bars = mean)",
        x=0.01,
        ha="left",
        fontsize=11,
        color="#191919",
    )
    fig.text(
        0.99,
        0.975,
        "* uses past target values (extra information)",
        ha="right",
        va="top",
        fontsize=7,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", choices=["static", "sequence", "references", "summary"], required=True
    )
    parser.add_argument("--config", default=str(REPO / "configs" / "phase2_pilot.json"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.part == "references":
        run_references(config)
        return
    if args.part == "summary":
        summary = summarize(config)
        write_manifest(OUT / "summary.json", summary=summary)
        make_figure(OUT / "phase2_pilot_results.png")
        log(json.dumps(summary["gate"]))
        return
    metadata = run_metadata(REPO)
    write_manifest(
        OUT / f"manifest_{args.part}.json", metadata=metadata, config=config, part=args.part
    )
    log(f"start {args.part} at git {metadata['git']['sha'][:10]} dirty={metadata['git']['dirty']}")
    run_part(args.part, config)
    log(f"done {args.part}")


if __name__ == "__main__":
    main()
