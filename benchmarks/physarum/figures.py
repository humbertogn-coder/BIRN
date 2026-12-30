"""Figures of physarum-v1 from the stored runs."""

from __future__ import annotations

import json
import pickle

import common as C
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from birn.physarum import network as N
from birn.physarum import tasks as T

COL = {"Physarum": "#f47230", "conventional": "#00b894", "static transport": "#257de0"}
FAM = {m: "conventional" for m in ("gru_params", "gru_states", "hebbian", "fast_weights", "fwp")}
FAM |= {"P0_fixed": "static transport", "P0_extra_states": "static transport"}
S = json.loads((C.ART / "summary.json").read_text())


def col(m):
    return COL[FAM.get(m, "Physarum")]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(C.ART / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def legend(fig):
    h = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in COL.items()]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))


def accuracy():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, t, k, lab in (
        (axes[0], "assoc", "mse_20", "association MSE, delay 20 (0.75 = mean of values)"),
        (axes[1], "switch", "nrmse", "switching NRMSE"),
    ):
        tab = S["table"][t]
        for i, m in enumerate(sorted(tab, key=lambda m: np.median(tab[m][k]))):
            v = tab[m][k]
            ax.plot(v, [i] * len(v), "o", color=col(m), ms=5, alpha=0.6)
            ax.plot(np.median(v), i, "|", color=col(m), ms=16, mew=2.5)
        ax.set_yticks(range(len(tab)), sorted(tab, key=lambda m: np.median(tab[m][k])), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        style(ax)
    fig.suptitle("Test error per seed (dots) and median (bar)", fontsize=11)
    legend(fig)
    fig.tight_layout()
    save(fig, "physarum_accuracy.png")


def memory():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ("P2_x", "P2_small_world", "hebbian", "fwp", "gru_params")
    acts = {"pred": "keep both", "reset_nodes": "reset nodes", "reset_edges": "reset edges"}
    acts |= {"reset_both": "reset both"}
    for j, (a, lab) in enumerate(acts.items()):
        y = [np.mean([r["mse"][a] for r in S["retention"][f"{m}_20"]]) for m in names]
        c = ("#0e3d7e", "#2370cd", "#84b9f3", "#c9c9c9")[j]
        axes[0].bar(np.arange(len(names)) + 0.2 * (j - 1.5), y, 0.18, color=c, label=lab)
    axes[0].set_xticks(range(len(names)), names, fontsize=8)
    axes[0].set_ylabel("association MSE, delay 20")
    axes[0].set_title("State resets between storage and query", fontsize=10)
    axes[0].set_ylim(0, 1.75)
    axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
    lines = {"P2_x": "-", "P0_extra_states": "-", "fwp": "-", "hebbian": "--", "gru_params": ":"}
    for m, ls in lines.items():
        y = [np.median(S["table"]["assoc"][m][f"mse_{d}"]) for d in (20, 50, 100)]
        axes[1].plot((20, 50, 100), y, ls, marker="o", color=col(m))
        axes[1].annotate(
            m,
            (100, y[-1]),
            xytext=(5, {"gru_params": 5, "P0_extra_states": -11}.get(m, -3)),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1].set_xlim(15, 130)
    axes[1].set_xlabel("delay (steps); trained on 0-20")
    axes[1].set_ylabel("association MSE (median of seeds)")
    axes[1].set_title("Forgetting beyond the trained delay", fontsize=10)
    for ax in axes:
        style(ax)
    fig.tight_layout()
    save(fig, "physarum_memory.png")


def cost():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    tab = S["table"]["assoc"]
    names = ("P2_x", "P2_linear", "P2_small_world", "gru_params", "gru_states", "hebbian")
    for ax, k, lab in (
        (axes[0], "infer_us", "inference time (us per step and sequence, batch 256)"),
        (axes[1], "states", "dynamic states"),
        (axes[2], "params", "core parameters"),
    ):
        for m in (*names, "fast_weights", "fwp"):
            y = np.median(tab[m]["mse_20"])
            ax.plot(tab[m][k], y, "o", color=col(m), ms=7)
            if ax is axes[0]:
                ax.annotate(
                    m,
                    (tab[m][k], y),
                    xytext=(6, -10 if m == "hebbian" else 4),
                    textcoords="offset points",
                    fontsize=7,
                )
        ax.set_xscale("log")
        if k == "states":
            ax.set_xticks([7, 20, 55], ["7", "20", "55"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(lab, fontsize=9)
        style(ax)
    axes[0].set_xlim(0.1, 25)
    axes[0].set_ylabel("association MSE, delay 20 (median)")
    legend(fig)
    fig.tight_layout()
    save(fig, "physarum_cost.png")


def switching():
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tab = S["table"]["switch"]
    dy = {"gru_params": -9, "P0_extra_states": -4, "P2_linear": 3}
    for m, ls in {
        "P0_fixed": "-", "P2_linear": "-", "P0_extra_states": "--",
        "gru_params": ":", "gru_states": "-",
    }.items():  # fmt: skip
        y = tab[m]["by_since"]
        ax.plot(range(15), y, ls, color=col(m), lw=2)
        ax.annotate(
            m, (14, y[-1]), xytext=(6, dy.get(m, -3)), textcoords="offset points", fontsize=8
        )
    ax.set_xlim(0, 17.5)
    ax.set_xlabel("steps since the hidden relation changed")
    ax.set_ylabel("NRMSE (mean of seeds)")
    ax.set_title("Adaptation after a switch, no gradient updates", fontsize=10)
    style(ax)
    save(fig, "physarum_switching.png")


def conductances():
    p = pickle.loads((C.ART / "final/assoc__P2_x__s0.pkl").read_bytes())
    p = jax.tree_util.tree_map(jnp.asarray, p)
    m = C.make("P2_x", "assoc")
    u, _ = T.association(np.random.default_rng(3), C.TEST_KEYS, 1, delay=20)
    s = N.rollout(m, p, jnp.asarray(u[0]))[1][0]
    d, x = np.asarray(s["D"]).T, np.asarray(s["x"]).T
    d = d[np.argsort(-d.max(1))]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[1, 2])
    lim = np.abs(x).max()
    a = axes[0].imshow(x, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    b = axes[1].imshow(d, aspect="auto", cmap="Blues", vmin=0)
    fig.colorbar(a, ax=axes[0], label="node state x")
    fig.colorbar(b, ax=axes[1], label="conductance D")
    axes[0].set_ylabel("node")
    axes[1].set_ylabel("edge (sorted by peak)")
    axes[1].set_xlabel("step: 0-3 store, 4-23 blank, 24-27 query")
    axes[0].set_title("One test episode of P2_x (seed 0)", fontsize=10)
    for ax in axes:
        for v in (3.5, 23.5):
            ax.axvline(v, color="#444444", lw=1, ls="--")
    fig.tight_layout()
    save(fig, "physarum_conductances.png")


if __name__ == "__main__":
    accuracy()
    memory()
    cost()
    switching()
    conductances()
