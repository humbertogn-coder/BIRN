"""Figures for hybrid-v1.

python benchmarks/hybrid/hybrid_figures.py CONFIG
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
from matplotlib import ticker

HERE = Path(__file__).resolve().parent
CHEM, BASE, REF = "#f47230", "#257de0", "#8c8c8c"
TEXT, GRID = "#191919", "#e6e6e6"
FRACTIONS = (1, 5, 10, 25, 50, 100)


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


def _plain_log(axis):
    fmt = ticker.FuncFormatter(lambda v, _: f"{v:g}")
    axis.set_major_formatter(fmt)
    axis.set_minor_formatter(ticker.NullFormatter())


def ratio_figure(summary, problems, path):
    panels = (
        ("H1", "chemical vs best activation\n(ID test, 100 % data)"),
        ("H4", "chemical vs best activation\n(OOD extrapolation)"),
        ("H5", "chemical vs best interaction control\n(ID test, 100 % data)"),
    )
    names = list(problems)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, (h, title) in zip(axes, panels, strict=True):
        _style(ax)
        cells = {c["problem"]: c for c in summary[h]["cells"]}
        for k, p in enumerate(names):
            c = cells[p]
            col = CHEM if c["win"] else (BASE if c["loss"] else REF)
            ax.plot(c["ratio"], k, "o", color=col, ms=7)
        ax.axvline(1.0, color=TEXT, lw=0.8)
        for v in (0.9, 1 / 0.9):
            ax.axvline(v, color=REF, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(
            ticker.FixedLocator(
                [0.1, 0.2, 0.5, 0.8, 1, 1.25, 2, 5, 10, 20, 50]
                if h != "H4"
                else [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
            )
        )
        _plain_log(ax.xaxis)
        ax.set_title(f"{h}: {title}", fontsize=9, color=TEXT)
        ax.set_xlabel("NMSE ratio chemical / baseline (< 1: chemical better)", fontsize=8)
    axes[0].set_yticks(
        range(len(names)),
        [f"{p}{' *' if problems[p].favourable else ''}" for p in names],
        fontsize=8,
    )
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=lab)
        for c, lab in (
            (CHEM, "chemical better (pre-registered rule)"),
            (BASE, "baseline better"),
            (REF, "no clear difference"),
        )
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "* favourable algebraic form", fontsize=7, color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def data_efficiency_figure(summary, sel, problems, path):
    names = list(problems)
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.6))
    by_slot = summary["nmse_gmean_by_slot"]
    for ax, p in zip(axes.ravel(), names, strict=False):
        _style(ax)
        cm, bm = sel["chosen"][p]["chem_A"], sel["chosen"][p]["base_A"]
        ax.plot(FRACTIONS, by_slot[p][cm][:6], "-o", color=CHEM, ms=4, lw=2, label=cm)
        ax.plot(FRACTIONS, by_slot[p][bm][:6], "-s", color=BASE, ms=4, lw=2, label=bm)
        if "gelu" not in (cm, bm):
            ax.plot(FRACTIONS, by_slot[p]["gelu"][:6], "--", color=REF, lw=1.2, label="gelu")
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax.xaxis)
        ax.set_title(f"{p} (group {problems[p].group})", fontsize=9, color=TEXT)
        ax.legend(frameon=False, fontsize=6, loc="upper right")
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    fig.supxlabel("training data (% of 2000 samples)", fontsize=9)
    fig.supylabel("test NMSE (geometric mean of 5 seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_figure(cost, path):
    names = list(cost)
    ref = cost["gelu"]
    tr = [cost[m]["train_step_us"] / ref["train_step_us"] for m in names]
    inf = [cost[m]["inference_ms"] / ref["inference_ms"] for m in names]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    _style(ax)
    x = np.arange(len(names))
    ax.bar(x - 0.2, tr, 0.38, color=CHEM, label="training step")
    ax.bar(x + 0.2, inf, 0.38, color=BASE, label="inference")
    ax.axhline(1.0, color=TEXT, lw=0.8)
    ax.axhline(1.25, color=REF, lw=0.8, ls="--")
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("time relative to GELU MLP (width 32)", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("hybrid_run_f", "run.py")
    cfg = run.load(argv[0])
    sel = run.load(run.selection_path(cfg))
    d = run.out_dir(cfg)
    summary = json.loads((d / "summary.json").read_text())
    ratio_figure(summary, run.P.PROBLEMS, d / "hybrid_ratios.png")
    data_efficiency_figure(summary, sel, run.P.PROBLEMS, d / "hybrid_data_efficiency.png")
    if (d / "cost.json").exists():
        cost_figure(json.loads((d / "cost.json").read_text()), d / "hybrid_cost.png")
    print("figures written to", d)


if __name__ == "__main__":
    main()
