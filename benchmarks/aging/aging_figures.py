"""Figures for aging-physics-v1 (English labels; validated categorical palette, fixed order)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

COLORS = {
    "birn_physics": "#257de0",
    "mechanistic": "#f47230",
    "pinn": "#00b894",
    "semi_empirical": "#f2a600",
    "neural_ode": "#ee7fac",
    "gru": "#008a17",
    "lstm": "#6a4ce2",
}
LABELS = {
    "birn_physics": "BIRN-Physics (reaction network, learned orders)",
    "mechanistic": "Mechanistic (correct rate laws, fitted)",
    "pinn": "PINN (same equations, soft constraint)",
    "semi_empirical": "Semi-empirical (power laws)",
    "neural_ode": "Neural ODE",
    "gru": "GRU",
    "lstm": "LSTM",
}
MARKERS = {
    m: ("o" if m in ("birn_physics", "mechanistic", "pinn", "semi_empirical") else "s")
    for m in COLORS
}
SET_TITLES = {
    "id": "In distribution",
    "temperature": "Unseen temperatures (0-8 and 42-50 C)",
    "current": "Unseen charge currents (1.4-2 C)",
    "kinetics": "One rate constant x3",
    "unmodelled": "Unmodelled knee (secondary)",
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _plain_log_ticks(ax):
    fmt = ticker.FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(2.0, 3.0, 5.0)))
    ax.yaxis.set_minor_formatter(fmt)
    ax.tick_params(axis="y", which="minor", labelsize=7, colors=MUTED)


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)


def data_efficiency(cfg, summary, path):
    fractions = cfg["design"][0]["fractions"]
    sets = list(cfg["test_sets"])
    fig, axes = plt.subplots(1, len(sets), figsize=(4.0 * len(sets), 4.4), squeeze=False)
    for ax, s in zip(axes[0], sets, strict=True):
        _style(ax)
        table = summary["errors"][f"medium|{s}"]
        for m in COLORS:
            xs, ys, es = [], [], []
            for f in fractions:
                e = table[m][str(f)]
                if e["mean"] is None:
                    continue
                xs.append(100 * f)
                ys.append(e["mean"])
                es.append(e["sd"])
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                color=COLORS[m],
                marker=MARKERS[m],
                markersize=4.5,
                linewidth=1.8,
                capsize=2,
                label=LABELS[m],
            )
        oracle = table["oracle"]["mean"]
        if oracle is not None:
            ax.axhline(oracle, color=MUTED, linestyle="--", linewidth=1.2)
            ax.annotate(
                "true model",
                (100, oracle),
                textcoords="offset points",
                xytext=(-2, 4),
                ha="right",
                fontsize=7.5,
                color=MUTED,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log_ticks(ax)
        ax.set_xticks([100 * f for f in fractions], [f"{100 * f:g}" for f in fractions])
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("Training cells (% of 100)", fontsize=8.5, color=INK)
        ax.set_title(SET_TITLES[s], loc="left", fontsize=9.5, color=INK)
    axes[0][0].set_ylabel(
        "Capacity forecast RMSE, cycles 61-600 (pp, log)", fontsize=8.5, color=INK
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=4, frameon=False, fontsize=8.5, labelcolor=INK
    )
    fig.suptitle(
        "aging-physics-v1 - data efficiency and extrapolation, medium noise; "
        "mean +/- SD over 5 seeds (lower is better)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def noise(cfg, summary, path):
    sets = ["id", "temperature", "current", "kinetics"]
    levels = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, len(sets), figsize=(15.5, 4.2), squeeze=False)
    for ax, s in zip(axes[0], sets, strict=True):
        _style(ax)
        for m in COLORS:
            ys = []
            for lvl in levels:
                e = summary["errors"].get(f"{lvl}|{s}", {}).get(m, {}).get("0.1", {})
                ys.append(e.get("mean"))
            if all(v is not None for v in ys):
                ax.plot(
                    range(3), ys, color=COLORS[m], marker=MARKERS[m], linewidth=1.8, label=LABELS[m]
                )
        oracle = [
            summary["errors"].get(f"{lvl}|{s}", {}).get("oracle", {}).get("mean") for lvl in levels
        ]
        if all(v is not None for v in oracle):
            ax.plot(
                range(3), oracle, color=MUTED, linestyle="--", linewidth=1.2, label="true model"
            )
        ax.set_yscale("log")
        _plain_log_ticks(ax)
        ax.set_xticks(range(3), ["low", "medium", "high"])
        ax.set_xlabel("Measurement noise", fontsize=8.5, color=INK)
        ax.set_title(SET_TITLES[s], loc="left", fontsize=9.5, color=INK)
    axes[0][0].set_ylabel("Capacity forecast RMSE (pp, log)", fontsize=8.5, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=4, frameon=False, fontsize=8.5, labelcolor=INK
    )
    fig.suptitle(
        "aging-physics-v1 - robustness to noise, 10 training cells; mean over 5 seeds",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def recovery(cfg, summary, path):
    from birn.aging.generator import TRUE_PARAMETERS

    fractions = cfg["design"][0]["fractions"]
    keys = [
        ("Ea_s", "SEI activation energy (kJ/mol)"),
        ("Ea_p", "Plating apparent activation energy (kJ/mol)"),
        ("Ea_o", "Oxidation activation energy (kJ/mol)"),
        ("alpha", "Plating order in charge current"),
    ]
    fig, axes = plt.subplots(1, len(keys), figsize=(16, 4.2), squeeze=False)
    for ax, (k, title) in zip(axes[0], keys, strict=True):
        _style(ax)
        for m in ("birn_physics", "mechanistic", "pinn", "semi_empirical"):
            xs, ys, es = [], [], []
            for f in fractions:
                e = summary["recovery"].get(f"{m}|medium|{f}")
                if e is None:
                    continue
                xs.append(100 * f)
                ys.append(e[k]["mean"])
                es.append(e[k]["sd"])
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                color=COLORS[m],
                marker="o",
                markersize=4.5,
                linewidth=1.8,
                capsize=2,
                label=LABELS[m],
            )
        ax.axhline(TRUE_PARAMETERS[k], color=INK, linestyle="--", linewidth=1.0)
        ax.annotate(
            "true",
            (1, TRUE_PARAMETERS[k]),
            textcoords="offset points",
            xytext=(2, 4),
            fontsize=7.5,
            color=INK,
        )
        ax.set_xscale("log")
        ax.set_xticks([100 * f for f in fractions], [f"{100 * f:g}" for f in fractions])
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("Training cells (% of 100)", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncols=4, frameon=False, fontsize=8.5, labelcolor=INK
    )
    fig.suptitle(
        "aging-physics-v1 - recovered kinetic parameters, medium noise; mean +/- SD over 5 seeds",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def make(cfg, summary, out: Path):
    for name, fn in (
        ("data_efficiency", data_efficiency),
        ("noise", noise),
        ("recovery", recovery),
    ):
        path = out / f"aging-physics-v1_{name}.png"
        fn(cfg, summary, path)
        print(f"Wrote {path}")
    _ = np
