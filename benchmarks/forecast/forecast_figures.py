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
    "ude_seq": "hybrid",
    "phys_gbt": "hybrid",
    "ens_hybrid": "hybrid",
}
# First three categorical slots of the validated reference palette (all-pairs safe), and a
# neutral grey for the protocol-blind baseline; every dot is also labelled by its row.
COLOR = {"baseline": "#8c8c8c", "physics": "#257de0", "black box": "#00b894", "hybrid": "#f47230"}
SIZE_RAMP = ("#84b9f3", "#2370cd", "#0e3d7e")  # ordinal blue ramp: small -> full training set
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


def _log_ticks(ax):
    """Log x axis labelled only at 1-2-3-5 steps (no crowded minor labels)."""
    ax.set_xscale("log")
    ticks = [m * 10.0**e for e in (-2, -1, 0, 1) for m in (1, 1.5, 2, 3, 5)]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _ci(x, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, x.size, (5000, x.size))].mean(1)
    return np.quantile(m, [0.025, 0.975])


def accuracy_figure(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = sorted(res, key=lambda m: float(np.mean(res[m]["test_id"]["rmse"])))
    n_id = len(res[order[0]]["test_id"]["rmse"])
    n_ood = len(res[order[0]]["test_ood"]["rmse"])
    for ax, split, title in zip(
        axes,
        ("test_id", "test_ood"),
        (
            f"Test, same protocol range ({n_id} cells)",
            f"Test, out-of-range conditions ({n_ood} cells)",
        ),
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
        _log_ticks(ax)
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
                f"{split} cell {b['seeds'][i]}\n"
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


def failures_figure(data, ens, res, models, path, n_cells=2):
    """Exploratory: the test_ood cells with the largest forecast error of the first model."""
    b = data.batches["test_ood"]
    worst = np.argsort(-res[models[0]]["test_ood"]["rmse"])[:n_cells]
    fig, axes = plt.subplots(1, n_cells, figsize=(10, 3.6), sharey=True)
    styles = {
        models[0]: ("-", COLOR["hybrid"]),
        models[1]: ("--", COLOR["black box"]),
        "phys": (":", COLOR["physics"]),
    }
    n = np.arange(250)
    for ax, i in zip(np.atleast_1d(axes), worst, strict=True):
        _style(ax)
        ax.plot(n, 100 * b["q"][i], ".", color="#bdbdbd", ms=2, label="measured")
        ax.axvspan(0, 50, color="#f2f2f2", zorder=0)
        for m, (ls, c) in styles.items():
            ax.plot(n[51:], 100 * ens[m]["test_ood"]["q"][i][51:], ls, color=c, lw=1.8, label=m)
        ax.set_title(
            f"test_ood cell {b['seeds'][i]}\n"
            + ", ".join(
                f"{t:.0f}°C/{r:.1f}C" for t, r in zip(b["temps"][i], b["rates"][i], strict=True)
            ),
            fontsize=7,
        )
        ax.set_xlabel("cycle (grey band: observed early window)", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("discharge capacity (% of 5 Ah)", fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sizes_figure(summary, path):
    """Rows = models (sorted by full-data error), one dot per training-set size."""
    tab = summary.get("sizes_table")
    if not tab:
        return
    tab = {int(n): v for n, v in tab.items()}
    sizes = sorted(tab)
    models = sorted(
        set.intersection(*[set(tab[n]) for n in sizes]) - {"curve"},
        key=lambda m: tab[sizes[-1]][m],
    )
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(models) + 1.4))
    _style(ax)
    for k, m in enumerate(models):
        ys = [tab[n][m] for n in sizes]
        ax.plot(ys, [k] * len(ys), "-", color=GRID, lw=2, zorder=1)
        for y, c in zip(ys, SIZE_RAMP, strict=False):
            ax.plot(y, k, "o", color=c, ms=7, zorder=2, mec="white", mew=1)
    ax.set_yticks(range(len(models)), models, fontsize=8)
    ax.invert_yaxis()
    _log_ticks(ax)
    ax.set_xlabel("test_id capacity forecast RMSE (% of nominal), mean over cells", fontsize=8)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, mec="white", label=f"{n} training cells")
        for n, c in zip(sizes, SIZE_RAMP, strict=False)
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(handles),
    )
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
    failures_figure(
        data, ens, res, [sel["hybrid"], sel["black_box"]], root / "forecast_ood_failures.png"
    )
    print("figures written to", root)


if __name__ == "__main__":
    main()
