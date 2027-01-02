"""BIRN-Plant Phase 1 example: memory kernels, exact-vs-numerical agreement and CPU timing.

Not a benchmark: no task is learned and no held-out data is evaluated. The script

1. draws the residence-time densities of the memory primitives (one mixed tank, tanks in
   series, pure delay) for the same mean residence time;
2. drives a 32-tank line with a random piecewise-constant input and compares the exact
   zero-order-hold transition with the adaptive solver used for training so far
   (``birn.network.TRAINING_SOLVER``) and with a tight reference solve of the same equations;
3. times both implementations (forward rollout, and gradient of a variable-projection
   objective) on CPU, separating compilation from execution.

Run from the repository root (about one minute on 2 CPU cores):

    python examples/plant_memory.py

Outputs (Git-ignored): ``artifacts/plant_phase1/plant_memory.png`` and ``plant_memory.json``.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from birn import SolverConfig, solve  # noqa: E402
from birn.network import TRAINING_SOLVER  # noqa: E402
from birn.plant import (  # noqa: E402
    cascade_matrices,
    cascade_rollout,
    erlang_rtd,
    tanks_in_series_rates,
)
from birn.provenance import run_metadata, write_manifest  # noqa: E402
from birn.readout import ridge_fit, ridge_predict  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "artifacts" / "plant_phase1"

CONFIG = {
    "example": "plant-memory-phase1",
    "mean_residence_time": 8.0,
    "kernel_tank_counts": [1, 4, 16, 64],
    "line_tanks": 32,
    "line_total_time": 12.0,
    "sequence_length": 1000,
    "agreement_length": 200,
    "input_seed": 20261210,
    "ridge_alpha": 1e-6,
    "washout": 50,
    "timing_repeats": 5,
    "tight_solver": {"method": "tsit5", "rtol": 1e-10, "atol": 1e-12},
}

# Sequential blue ramp (light to dark = few to many tanks) and two categorical slots from the
# project palette; text stays in neutral inks.
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def numerical_rollout(inputs, rates, solver):
    """Same equations, integrated interval by interval with an adaptive solver."""
    a, b = cascade_matrices(rates)
    ts = jnp.array([0.0, 1.0])

    def body(state, u):
        result = solve(lambda t, x, feed: a @ x + b * feed, state, ts, u, solver)
        state = jnp.where(result.success, result.ys[-1], jnp.nan)
        return state, state

    _, states = jax.lax.scan(body, jnp.zeros(rates.shape[0], dtype=inputs.dtype), inputs)
    return states


def reduced_loss(rollout):
    """Variable-projection objective: ridge readout on the line, gradient in total time."""
    washout, alpha = CONFIG["washout"], CONFIG["ridge_alpha"]

    def loss(total_time, inputs, targets):
        rates = tanks_in_series_rates(CONFIG["line_tanks"], total_time)
        features = rollout(inputs, rates)[washout:]
        fit = ridge_fit(features, targets[washout:], alpha)
        return jnp.mean((ridge_predict(fit, features) - targets[washout:]) ** 2)

    return loss


def timed(fn, *args):
    """Return (first-call seconds including compilation, median seconds of later calls)."""
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - start
    repeats = []
    for _ in range(CONFIG["timing_repeats"]):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        repeats.append(time.perf_counter() - start)
    return first, statistics.median(repeats)


def kernels():
    mean_time = CONFIG["mean_residence_time"]
    t = np.linspace(0.0, 2.5 * mean_time, 1001)
    curves = {n: np.asarray(erlang_rtd(t, n, n / mean_time)) for n in CONFIG["kernel_tank_counts"]}
    return t, curves


def agreement(inputs, rates):
    exact = cascade_rollout(inputs, rates)
    training = numerical_rollout(inputs, rates, TRAINING_SOLVER)
    tight = numerical_rollout(inputs, rates, SolverConfig(**CONFIG["tight_solver"]))
    return {
        "training_solver": np.abs(np.asarray(training - exact)).max(axis=1),
        "tight_solver": np.abs(np.asarray(tight - exact)).max(axis=1),
    }


def timings(inputs, targets):
    rates = tanks_in_series_rates(CONFIG["line_tanks"], CONFIG["line_total_time"])
    total_time = jnp.asarray(CONFIG["line_total_time"])
    variants = {
        "exact": cascade_rollout,
        "numerical": lambda u, r: numerical_rollout(u, r, TRAINING_SOLVER),
    }
    rows = {}
    for name, rollout in variants.items():
        forward = jax.jit(rollout)
        gradient = jax.jit(jax.value_and_grad(reduced_loss(rollout)))
        first_f, run_f = timed(forward, inputs, rates)
        first_g, run_g = timed(gradient, total_time, inputs, targets)
        value, grad = gradient(total_time, inputs, targets)
        rows[name] = {
            "forward_first_call_s": first_f,
            "forward_run_s": run_f,
            "gradient_first_call_s": first_g,
            "gradient_run_s": run_g,
            "reduced_loss": float(value),
            "d_loss_d_total_time": float(grad),
        }
    # Reference gradient of the same objective with the tight solver, and the conditioning of
    # the standardized line features: they explain the gap between the two gradients above.
    tight = SolverConfig(**CONFIG["tight_solver"])
    tight_loss = reduced_loss(lambda u, r: numerical_rollout(u, r, tight))
    rows["tight_reference"] = {
        "d_loss_d_total_time": float(jax.grad(tight_loss)(total_time, inputs, targets))
    }
    features = np.asarray(cascade_rollout(inputs, rates))[CONFIG["washout"] :]
    singular = np.linalg.svd((features - features.mean(0)) / features.std(0), compute_uv=False)
    rows["feature_condition_number"] = float(singular[0] / singular[-1])
    return rows


def figure(t, curves, errors, path):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    mean_time = CONFIG["mean_residence_time"]

    # Direct labels placed where each curve is clear of the others: (time, ha, offset).
    anchors = {1: (1.2, "left", (6, 5)), 4: (12.8, "left", (4, 6)), 16: (6.1, "right", (-6, 3))}
    for color, (n, density) in zip(RAMP, curves.items(), strict=True):
        left.plot(t, density, color=color, linewidth=2)
        peak_time = t[int(np.argmax(density))]
        at, align, offset = anchors.get(n, (peak_time - 0.35, "right", (-6, 0)))
        left.annotate(
            "1 tank" if n == 1 else f"{n} tanks",
            (at, float(np.interp(at, t, density))),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            color=INK,
            fontsize=9,
        )
    left.axvline(mean_time, color=MUTED, linewidth=1.2, linestyle="--")
    left.annotate(
        "pure delay\n(ideal plug flow)",
        (mean_time, left.get_ylim()[1] * 0.97),
        textcoords="offset points",
        xytext=(8, 0),
        ha="left",
        va="top",
        color=MUTED,
        fontsize=9,
    )
    left.set_xlabel("Residence time (sampling intervals)")
    left.set_ylabel("Residence-time density")
    left.set_title(
        f"Tanks in series with mean residence time {mean_time:g}: spread = mean / sqrt(N)",
        loc="left",
        fontsize=10,
        color=INK,
    )
    left.set_xlim(0.0, t[-1])
    left.set_ylim(bottom=0.0)
    left.grid(axis="y", color="#e6e6e6", linewidth=0.8)

    steps = np.arange(1, len(errors["training_solver"]) + 1)
    floor = 1e-17
    right.semilogy(
        steps,
        np.maximum(errors["training_solver"], floor),
        color=BLUE,
        linewidth=2,
        label="training solver (rtol 1e-6, atol 1e-8)",
    )
    right.semilogy(
        steps,
        np.maximum(errors["tight_solver"], floor),
        color=ORANGE,
        linewidth=2,
        label="tight reference solver (rtol 1e-10, atol 1e-12)",
    )
    right.set_xlabel("Sampling interval")
    right.set_ylabel("Max. abs. difference from the exact transition")
    right.set_title(
        f"{CONFIG['line_tanks']}-tank line, random input: adaptive solver vs exact update",
        loc="left",
        fontsize=10,
        color=INK,
    )
    right.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    right.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)

    fig.suptitle(
        "BIRN-Plant Phase 1 (illustration, not a benchmark)", x=0.01, ha="left", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CONFIG["input_seed"])
    inputs = jnp.asarray(rng.uniform(0.0, 1.0, CONFIG["sequence_length"]))
    # Arbitrary smooth target for the timing objective only (no learning claim is made).
    targets = jnp.asarray(rng.uniform(0.0, 1.0, (CONFIG["sequence_length"], 1)))
    rates = tanks_in_series_rates(CONFIG["line_tanks"], CONFIG["line_total_time"])

    t, curves = kernels()
    errors = agreement(inputs[: CONFIG["agreement_length"]], rates)
    rows = timings(inputs, targets)
    figure(t, curves, errors, OUT / "plant_memory.png")

    exact_grad = rows["exact"]["d_loss_d_total_time"]
    metrics = {
        "kernel_spread_over_mean": {str(n): 1.0 / np.sqrt(n) for n in curves},
        "max_abs_difference_training_solver": float(errors["training_solver"].max()),
        "max_abs_difference_tight_solver": float(errors["tight_solver"].max()),
        "timing": {name: rows[name] for name in ("exact", "numerical")},
        "speedup_forward": rows["numerical"]["forward_run_s"] / rows["exact"]["forward_run_s"],
        "speedup_gradient": rows["numerical"]["gradient_run_s"] / rows["exact"]["gradient_run_s"],
        "gradient_relative_difference_training_solver": abs(
            rows["numerical"]["d_loss_d_total_time"] - exact_grad
        )
        / abs(exact_grad),
        "gradient_relative_difference_tight_solver": abs(
            rows["tight_reference"]["d_loss_d_total_time"] - exact_grad
        )
        / abs(exact_grad),
        "line_feature_condition_number": rows["feature_condition_number"],
    }
    write_manifest(
        OUT / "plant_memory.json", metadata=run_metadata(REPO), config=CONFIG, metrics=metrics
    )

    print(
        "Exact vs training solver, max abs state difference: "
        f"{metrics['max_abs_difference_training_solver']:.2e}"
    )
    print(
        "Exact vs tight solver,    max abs state difference: "
        f"{metrics['max_abs_difference_tight_solver']:.2e}"
    )
    print(
        f"{'implementation':<12}{'forward (s)':>14}{'gradient (s)':>14}"
        f"{'first fwd (s)':>15}{'first grad (s)':>16}"
    )
    for name in ("exact", "numerical"):
        row = rows[name]
        print(
            f"{name:<12}{row['forward_run_s']:>14.5f}{row['gradient_run_s']:>14.5f}"
            f"{row['forward_first_call_s']:>15.2f}{row['gradient_first_call_s']:>16.2f}"
        )
    print(
        f"Speed-up of the exact update: forward {metrics['speedup_forward']:.0f}x, "
        f"gradient {metrics['speedup_gradient']:.0f}x"
    )
    print(
        "Gradient of the reduced objective, relative difference from the exact update: "
        f"training solver {metrics['gradient_relative_difference_training_solver']:.1e}, "
        f"tight solver {metrics['gradient_relative_difference_tight_solver']:.1e}"
    )
    print(
        "Condition number of the standardized line features: "
        f"{metrics['line_feature_condition_number']:.1e}"
    )
    print(f"Wrote {OUT / 'plant_memory.png'} and {OUT / 'plant_memory.json'}")


if __name__ == "__main__":
    main()
