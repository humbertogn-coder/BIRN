"""Figures for interrogation-v1 (evaluation results).

Usage: python benchmarks/interrogation/interrogation_figures.py CONFIG
Writes PNGs next to the results (Git-ignored artifacts).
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
# categorical slots in fixed order (reference palette), plus a marker per strategy
COLORS = {
    "constant": "#257de0",
    "constant_d": "#f47230",
    "random": "#00b894",
    "d_optimal": "#f2a600",
    "ds_optimal": "#ee7fac",
}
MARKERS = {"constant": "s", "constant_d": "D", "random": "o", "d_optimal": "^", "ds_optimal": "v"}
LABELS = {
    "constant": "constant matrix",
    "constant_d": "constant, D-optimal",
    "random": "random varied",
    "d_optimal": "D-optimal varied",
    "ds_optimal": "Ds-optimal varied",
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
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT, labelsize=8)


def metrics_vs_budget(summary, cfg, path):
    means = summary["means"]
    panels = [
        ("p_true", "P(true mechanisms)", ("known", "partial", "unknown")),
        ("ea_err", "|ΔEa| (kJ/mol)", ("known", "partial", "unknown")),
        ("rmse", "Extrapolation RMSE (pp)", ("known", "partial", "unknown")),
        ("detect", "Relaxation test fires", ("known", "partial", "unknown")),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(10, 11), sharex=True)
    budgets = cfg["budgets"]
    for i, (metric, ylabel, kinds) in enumerate(panels):
        for j, kind in enumerate(kinds):
            ax = axes[i, j]
            _style(ax)
            for s in cfg["strategies"]:
                ys = [means.get(f"{kind}|{s}|{b}|medium", {}).get(metric) for b in budgets]
                ax.plot(
                    budgets, ys, color=COLORS[s], marker=MARKERS[s], lw=2, ms=6, label=LABELS[s]
                )
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(b) for b in budgets])
            if metric in ("ea_err", "rmse"):
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(
                    kind if kind != "known" else "known (correct models)", color=TEXT, fontsize=10
                )
            if j == 0:
                ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
            if metric == "detect" and kind == "known":
                ax.set_title("false alarms (known)", color=TEXT, fontsize=9)
            if i == 3:
                ax.set_xlabel("cells (budget)", color=TEXT, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def designs_figure(designs, path):
    levels = designs["levels"]
    order = ["constant", "constant_d", "d_optimal", "ds_optimal"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    cmap = matplotlib.colors.ListedColormap(["#a6cdf5", "#f2a600", "#ec4647"])
    for ax, name in zip(axes, order, strict=True):
        seqs = np.asarray(designs["strategies"][name]["sequences"])
        temp = np.array([[levels[k][0] for k in row] for row in seqs])
        cur = np.array([[levels[k][1] for k in row] for row in seqs])
        ax.imshow(np.digitize(temp, [17, 32]), cmap=cmap, vmin=0, vmax=2, aspect="auto")
        for r in range(seqs.shape[0]):
            for c in range(seqs.shape[1]):
                ax.text(c, r, f"{cur[r, c]:g}C", ha="center", va="center", fontsize=7, color=TEXT)
        ax.set_title(LABELS[name], fontsize=9, color=TEXT)
        ax.set_xticks(range(4), ["1-50", "51-100", "101-150", "151-200"], fontsize=7)
        ax.set_yticks(
            range(seqs.shape[0]), [f"cell {i + 1}" for i in range(seqs.shape[0])], fontsize=7
        )
    handles = [
        matplotlib.patches.Patch(color=cmap(i), label=lab)
        for i, lab in enumerate(("10 °C", "25 °C", "40 °C"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        "Frozen batch designs (text: charge rate; colour: temperature)", fontsize=10, color=TEXT
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def birn_targets(summary, cfg, calib, path):
    means = summary["means"]
    names = ["0 °C/0.65C", "50 °C/0.65C", "25 °C/1.5C", "10 °C/1.0C"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, kind in zip(axes, ("known", "partial", "unknown"), strict=True):
        _style(ax)
        key = f"{kind}|d_optimal|8|medium"
        vals = {"textbook (BMA)": means[key].get("rmse_targets")}
        for v in cfg["fit"]["birn_variants"]:
            vals[f"BIRN-Physics {v}"] = means[key].get(f"birn_rmse_targets_{v}")
        x = np.arange(len(names))
        width = 0.26
        colors = ("#257de0", "#f47230", "#00b894")
        for k, (lab, ys) in enumerate(vals.items()):
            if ys is not None:
                ax.bar(x + (k - 1) * width, ys, width - 0.02, color=colors[k], label=lab)
        ax.set_xticks(x, names, fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"{kind}, D-optimal, 8 cells", fontsize=9, color=TEXT)
    axes[0].set_ylabel("Extrapolation RMSE (pp)", fontsize=9, color=TEXT)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    runner = _load("interrogation_runner_f", "run.py")
    calibration = _load("interrogation_calibration_f", "interrogation_calibrate.py")
    cfg = runner.load_config(argv[0])
    directory = runner.out_dir(cfg, "evaluation")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    calib = json.loads(calibration.calibration_path(cfg).read_text(encoding="utf-8"))
    designs = json.loads(runner.design_path(cfg).read_text(encoding="utf-8"))
    metrics_vs_budget(summary, cfg, directory / "interrogation_metrics_vs_budget.png")
    designs_figure(designs, directory / "interrogation_designs.png")
    birn_targets(summary, cfg, calib, directory / "interrogation_birn_targets.png")
    print("figures written to", directory)


if __name__ == "__main__":
    main()
