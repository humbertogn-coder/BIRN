"""Figures for forecast-v1.

python benchmarks/forecast/forecast_figures.py CONFIG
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
FAMILY = {
    "curve": "baseline",
    "phys": "physics",
    "gbt": "black box",
    "gru": "black box",
    "neural": "black box",
    "ude_mlp": "hybrid",
    "ude_kan": "hybrid",
    "ude_sparse": "hybrid",
    "phys_gbt": "hybrid",
    "ens_hybrid": "hybrid",
}
COLOR = {"baseline": "#8c8c8c", "physics": "#257de0", "black box": "#f2a600", "hybrid": "#f47230"}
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


def _ci(x, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, x.size, (5000, x.size))].mean(1)
    return np.quantile(m, [0.025, 0.975])


def accuracy_figure(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = sorted(res, key=lambda m: float(np.mean(res[m]["test_id"]["rmse"])))
    for ax, split, title in zip(
        axes,
        ("test_id", "test_ood"),
        ("Test, same protocol range (50 cells)", "Test, out-of-range conditions (30 cells)"),
        strict=True,
    ):
        _style(ax)
        for k, m in enumerate(order):
            x = res[m][split]["rmse"]
            lo, hi = _ci(x)
            c = COLOR[FAMILY[m]]
            ax.errorbar(
                x.mean(),
                k,
                xerr=[[x.mean() - lo], [hi - x.mean()]],
                fmt="o",
                color=c,
                ms=7,
                capsize=3,
                lw=1.5,
            )
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel("capacity forecast RMSE, cycles 52-250 (% of nominal)", fontsize=8)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in COLOR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def examples_figure(data, ens, models, path, n_cells=3):
    fig, axes = plt.subplots(2, n_cells, figsize=(12, 6.4), sharex=True)
    styles = {
        models[0]: ("-", COLOR["hybrid"]),
        models[1]: ("--", COLOR["black box"]),
        "phys": (":", COLOR["physics"]),
    }
    for row, split in enumerate(("test_id", "test_ood")):
        b = data.batches[split]
        err = np.mean(
            [np.abs(ens[m][split]["q"][:, 50:] - b["q_true"][:, 50:]).mean(1) for m in styles],
            axis=0,
        )
        picks = np.argsort(err)[[len(err) // 4, len(err) // 2, (3 * len(err)) // 4]]
        for col, i in enumerate(picks[:n_cells]):
            ax = axes[row, col]
            _style(ax)
            n = np.arange(250)
            ax.plot(n, 100 * b["q"][i], ".", color="#bdbdbd", ms=2, label="measured")
            ax.axvspan(0, 50, color="#f2f2f2", zorder=0)
            for m, (ls, c) in styles.items():
                q = ens[m][split]["q"][i]
                ax.plot(n[51:], 100 * q[51:], ls, color=c, lw=1.8, label=m)
            temps = b["temps"][i]
            rates = b["rates"][i]
            ax.set_title(
                f"{split} cell {b['seeds'][i]}: "
                + ", ".join(f"{t:.0f}°C/{r:.1f}C" for t, r in zip(temps, rates, strict=True)),
                fontsize=7,
            )
            if col == 0:
                ax.set_ylabel("discharge capacity (% of 5 Ah)", fontsize=8)
            if row == 1:
                ax.set_xlabel("cycle (grey band: observed early window)", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sizes_figure(summary, path):
    tab = summary.get("sizes_table")
    if not tab:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _style(ax)
    sizes = sorted(int(n) for n in tab)
    models = sorted(
        set.intersection(*[set(tab[str(n)] if str(n) in tab else tab[n]) for n in sizes])
    )
    for m in models:
        ys = [(tab[str(n)] if str(n) in tab else tab[n])[m] for n in sizes]
        ax.plot(sizes, ys, "-o", color=COLOR[FAMILY[m]], lw=1.8, ms=5)
        ax.annotate(
            m,
            (sizes[-1], ys[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7,
            va="center",
        )
    ax.set_xscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel("training cells", fontsize=8)
    ax.set_ylabel("test RMSE (% of nominal)", fontsize=8)
    ax.set_xlim(sizes[0] * 0.9, sizes[-1] * 1.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("forecast_run_f", "run.py")
    summ = _load("forecast_summary_f", "forecast_summary.py")
    cfg = run.load_cfg(argv[0])
    root = run.out_root(cfg)
    summary = json.loads((root / "summary.json").read_text())
    data = run.Data(cfg)
    res, ens = summ.collect(root / "final")
    summ.add_hybrid_ensemble(res, ens, data)
    accuracy_figure(res, root / "forecast_accuracy.png")
    sel = summary["selected"]
    examples_figure(data, ens, [sel["hybrid"], sel["black_box"]], root / "forecast_examples.png")
    sizes_figure(summary, root / "forecast_sizes.png")
    print("figures written to", root)


if __name__ == "__main__":
    main()
