"""Figures for forecast-v2.

python benchmarks/forecast/forecast_v2_figures.py configs/forecast/forecast_v2.json
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fig1 = _load("forecast_figures_v2f", "forecast_figures.py")
COLOR, FAMILY, TEXT = fig1.COLOR, fig1.FAMILY, fig1.TEXT


def rows_for(single, ens, ev2, n_seeds):
    """(label, family, marker, per-cell RMSE by split)."""
    rows = [(m, FAMILY[m], "o", single[m]) for m in single]
    rows += [(f"{m} ens{n_seeds[m]}", FAMILY[m], "D", ens[m]) for m in ens if n_seeds[m] > 1]
    rows.append(("ens_v2", "hybrid", "*", ev2))
    return rows


def accuracy_figure(rows, path, title_suffix):
    splits = ("test2_id", "test2_ood")
    rows = [r for r in rows if r[0] != "curve"]
    rows.sort(key=lambda r: float(np.mean(r[3]["val"])))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.3 * len(rows) + 1.6), sharey=True)
    for ax, split in zip(axes, splits, strict=True):
        fig1._style(ax)
        for k, (_, fam, marker, v) in enumerate(rows):
            x = v[split]
            lo, hi = fig1._ci(x)
            ax.errorbar(
                x.mean(),
                k,
                xerr=[[x.mean() - lo], [hi - x.mean()]],
                fmt=marker,
                color=COLOR[fam],
                ms=9 if marker == "*" else 6,
                capsize=3,
                lw=1.3,
            )
        n = len(rows[0][3][split])
        name = "same protocol range" if split == "test2_id" else "out-of-range conditions"
        ax.set_title(f"Fresh test cells, {name} ({n} cells){title_suffix}", fontsize=10)
        ax.set_xlabel("capacity forecast RMSE, cycles 52-250 (% of nominal)", fontsize=8)
        fig1._log_ticks(ax)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    axes[0].invert_yaxis()
    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", color="#555555", label="single model (mean of seeds)"
        ),
        plt.Line2D([], [], marker="D", ls="", color="#555555", label="seed ensemble"),
        plt.Line2D([], [], marker="*", ls="", color="#555555", ms=9, label="ens_v2"),
    ] + [
        plt.Line2D([], [], marker="s", ls="", color=c, label=f)
        for f, c in COLOR.items()
        if f != "baseline"
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("forecast_run_v2f", "run.py")
    summ = _load("forecast_v2_summary_f", "forecast_v2_summary.py")
    cfg = run.load_cfg(argv[0])
    root = run.out_root(cfg)
    for size, suffix in ((None, ""), (37, " - 37 training cells")):
        data = run.Data(cfg, splits=tuple(cfg["splits"]), n_train=size)
        single, ens, qens, n_seeds = summ.collect(root / "final", size, data, run.D)
        if not single:
            continue
        ev2, _ = summ.ensemble_v2(qens, cfg["ensemble_v2"], data, run.D)
        name = "forecast_v2_accuracy" + ("" if size is None else f"_n{size}") + ".png"
        accuracy_figure(rows_for(single, ens, ev2, n_seeds), root / name, suffix)
    print("figures written to", root)


if __name__ == "__main__":
    main()
