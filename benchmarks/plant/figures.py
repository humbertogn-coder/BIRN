"""Figures for the BIRN-Plant summaries (English labels; project palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SLOTS = [BLUE, ORANGE, AQUA, YELLOW]

# Small multiples for Phase 2: at most four series per panel.
PANELS = {
    "Pure delay taps": ["tapped_delay", "delay_uniform", "delay_learned"],
    "Parallel tanks / diagonal SSM": [
        "bank_logspaced",
        "bank_random",
        "bank_learned",
        "ssm_diagonal",
    ],
    "Tanks in series / gamma memory": [
        "cascade_fixed",
        "cascade_total",
        "cascade_stage",
        "gamma_learned",
    ],
    "Generic recurrent models": ["ssm_dense", "esn", "gru"],
}
LABELS = {
    "tapped_delay": "tapped delay line (lags 0..K-1)",
    "delay_uniform": "K taps evenly spread, fixed",
    "delay_learned": "K taps, delays learned",
    "bank_logspaced": "tank bank, log-spaced, fixed",
    "bank_random": "tank bank, random, fixed",
    "bank_learned": "tank bank, learned",
    "ssm_diagonal": "diagonal state-space, learned",
    "cascade_fixed": "tanks in series, fixed",
    "cascade_total": "tanks in series, total time learned",
    "cascade_stage": "tanks in series, every stage learned",
    "gamma_learned": "discrete gamma memory, learned",
    "ssm_dense": "dense linear state-space, learned",
    "esn": "echo state network, fixed",
    "gru": "GRU, learned",
}
PHASE3_LABELS = {
    "plant_hybrid": "plant: delays + tanks + reaction units (candidate)",
    "plant_weak": "plant: weak-reaction closed form (ablation)",
    "plant_product": "plant: explicit product units",
    "plant_linear": "plant: delays + tanks + series, no interaction",
    "tapped_delay32": "last 32 inputs, linear",
    "lag_product11": "lag products of the last 11 inputs (77 features)",
    "delay_mlp": "last 12 inputs + MLP-32",
    "esn32": "echo state network, 32",
    "gru16": "GRU-16",
    "gru32": "GRU-32",
    "birn_n4": "original BIRN (4 compartments)",
}
TASK_TITLES = {
    "recall": "Recall of the input at lags 1, 3, 5, 10, 20, 30 (mean test NRMSE)",
    "narma10": "NARMA-10 (test NRMSE)",
    "delayed_product": "Delayed product u[n] u[n-5] (test NRMSE)",
}


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)


def phase2(config: dict, summary: dict, path: Path) -> None:
    budgets = config["state_budgets"]
    tasks = [t for t in ("recall", "narma10") if t in summary]
    fig, axes = plt.subplots(
        len(tasks), len(PANELS), figsize=(15.5, 4.1 * len(tasks)), squeeze=False
    )
    for row, task in enumerate(tasks):
        for col, (title, families) in enumerate(PANELS.items()):
            ax = axes[row][col]
            _style(ax)
            for color, family in zip(SLOTS, families, strict=False):
                means, sds, xs = [], [], []
                for k in budgets:
                    entry = summary[task].get(f"{family}_k{k}")
                    if entry is None or entry["mean"] is None:
                        continue
                    xs.append(k)
                    means.append(entry["mean"])
                    sds.append(entry["sd"])
                if not xs:
                    continue
                ax.errorbar(
                    xs,
                    means,
                    yerr=sds,
                    color=color,
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    capsize=2,
                    label=LABELS[family],
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(b) for b in budgets])
            ax.set_ylim(bottom=0.0)
            ax.set_title(title, loc="left", fontsize=9.5, color=INK)
            ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="best")
            if col == 0:
                ax.set_ylabel(TASK_TITLES[task], fontsize=8.5, color=INK)
            if row == len(tasks) - 1:
                ax.set_xlabel("Features read out (K)", fontsize=8.5, color=INK)
    fig.suptitle(
        f"{config['experiment_id']} — memory operators with a linear readout; "
        "mean ± SD over 3 seeds (lower is better)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def phase3(config: dict, summary: dict, path: Path) -> None:
    tasks = [t for t in config["data"]["tasks"] if t in summary]
    fig, axes = plt.subplots(1, len(tasks), figsize=(7.6 * len(tasks), 5.0), squeeze=False)
    for ax, task in zip(axes[0], tasks, strict=True):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        table = {n: e for n, e in summary[task].items() if e["mean"] is not None}
        order = sorted(table, key=lambda n: table[n]["mean"], reverse=True)
        floor = 1e-7
        for y, name in enumerate(order):
            entry = table[name]
            color = BLUE if name.startswith("plant") else AQUA
            values = np.maximum(entry["values"], floor)
            ax.scatter(
                values, [y] * len(values), s=22, color=color, alpha=0.55, linewidths=0, zorder=3
            )
            ax.scatter(
                [max(entry["mean"], floor)],
                [y],
                s=70,
                color=color,
                edgecolors="white",
                linewidths=1.5,
                zorder=4,
            )
            ax.annotate(
                f"{entry['mean']:.3g}",
                (max(entry["mean"], floor), y),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.5,
                color=INK,
            )
        ax.set_yticks(
            range(len(order)), [PHASE3_LABELS.get(n, n) for n in order], fontsize=8.5, color=INK
        )
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1.0)
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=6))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel(
            "Test NRMSE (log scale; small dots = seeds, large dot = mean)", fontsize=8.5, color=INK
        )
        ax.set_title(TASK_TITLES.get(task, task), loc="left", fontsize=10, color=INK)
        ax.set_ylim(-0.6, len(order) - 0.3)
    handles = [
        plt.Line2D(
            [], [], marker="o", linestyle="", color=BLUE, markersize=8, label="plant models"
        ),
        plt.Line2D([], [], marker="o", linestyle="", color=AQUA, markersize=8, label="controls"),
    ]
    fig.legend(
        handles=handles, frameon=False, fontsize=9, loc="upper right", ncols=2, labelcolor=INK
    )
    fig.suptitle(
        f"{config['experiment_id']} — five confirmatory seeds, variable projection",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def make(config: dict, summary: dict, out: Path) -> None:
    if not summary:
        return
    path = out / f"{config['experiment_id']}.png"
    if "model_templates" in config:
        phase2(config, summary, path)
    else:
        phase3(config, summary, path)
    print(f"Wrote {path}")
