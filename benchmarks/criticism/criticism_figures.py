"""Figures for criticism-v1 (evaluation).

python benchmarks/criticism/criticism_figures.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
COLORS = {"conventional": "#257de0", "d_optimal": "#f2a600", "criticism": "#ee7fac"}
MARKERS = {"conventional": "s", "d_optimal": "^", "criticism": "o"}
LABELS = {
    "conventional": "conventional (constant)",
    "d_optimal": "D-optimal (parameters)",
    "criticism": "criticism design",
}
TEXT, GRID = "#191919", "#e6e6e6"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)


def detection_figure(summary, cfg, path):
    means = summary["means"]
    rows = [
        ("basic", "library_stat", "library test, capacity + CE"),
        ("diag", "library_stat", "library test, + voltage diagnostics"),
        ("basic", "relax_stat", "relaxation test, capacity + CE"),
    ]
    kinds = (
        ("sei", "false alarms (SEI only)"),
        ("plating", "plating (missing)"),
        ("cracking", "cracking (missing)"),
    )
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 8.5), sharex=True, sharey=True)
    for i, (obs, stat, label) in enumerate(rows):
        for j, (kind, title) in enumerate(kinds):
            ax = axes[i, j]
            _style(ax)
            for s in cfg["strategies"]:
                ys = [
                    means.get(f"{kind}|{s}|{b}", {}).get(f"detect|{obs}|{stat}")
                    for b in cfg["budgets"]
                ]
                ax.plot(
                    cfg["budgets"],
                    ys,
                    color=COLORS[s],
                    marker=MARKERS[s],
                    lw=2,
                    ms=6,
                    label=LABELS[s],
                )
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(cfg["budgets"])
            if i == 0:
                ax.set_title(title, fontsize=10, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"detection rate\n{label}", fontsize=8, color=TEXT)
            if i == len(rows) - 1:
                ax.set_xlabel("cells", fontsize=9, color=TEXT)
            if kind == "sei":
                ax.axhline(0.05, color="#9c9c9c", lw=1, ls="--")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def extrapolation_figure(summary, cfg, path, budget=4):
    means = summary["means"]
    models = (
        ("textbook", "textbook (SEI only)", "#257de0"),
        ("relaxed", "relaxed network", "#f47230"),
        ("best_extension", "textbook + best extension", "#00b894"),
    )
    kinds = ("sei", "plating", "cracking")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, s in zip(axes, cfg["strategies"], strict=True):
        _style(ax)
        x = np.arange(len(kinds))
        for k, (m, lab, col) in enumerate(models):
            ys = [
                means.get(f"{kind}|{s}|{budget}", {}).get(f"rmse|basic|{m}", np.nan)
                for kind in kinds
            ]
            ax.bar(x + (k - 1) * 0.27, ys, 0.25, color=col, label=lab)
        ax.set_xticks(x, kinds, fontsize=8)
        ax.set_yscale("log")
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=(2.0, 3.0, 5.0)))
        ax.yaxis.set_minor_formatter(fmt)
        ax.set_title(f"{LABELS[s]}, {budget} cells", fontsize=9, color=TEXT)
    axes[0].set_ylabel("extrapolation RMSE (% of capacity)", fontsize=9, color=TEXT)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("criticism_run_f", "run.py")
    cfg = run.load_config(argv[0])
    directory = run.out_dir(cfg, "evaluation")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    detection_figure(summary, cfg, directory / "criticism_detection.png")
    extrapolation_figure(summary, cfg, directory / "criticism_extrapolation.png")
    print("figures written to", directory)


if __name__ == "__main__":
    main()
