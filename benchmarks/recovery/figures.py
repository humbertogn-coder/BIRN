"""Figures of self-repair-v1 (PNG and vector PDF)."""

import json

import core as K
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {
    "P2_x": "#f47230",
    "fwp": "#00b894",
    "hebbian": "#257de0",
    "gru_params": "#8c8c8c",
    "gru_states": "#444444",
    "lstm": "#b9a7e8",
}
LAB = {
    "P2_x": "Physarum Hill",
    "fwp": "fast-weight programmer",
    "hebbian": "Hebbian",
    "gru_params": "GRU (params)",
    "gru_states": "GRU (states)",
    "lstm": "LSTM",
}
ARM = {
    "intact": ("#444444", "-"),
    "R0": ("#8c8c8c", "-"),
    "R1": ("#b9a7e8", "--"),
    "R2": ("#257de0", "-"),
    "R5": ("#f47230", "-"),
    "mean": ("#00b894", "--"),
    "R5_new_random": ("#f47230", ":"),
}
NAME = {
    "intact": "intact",
    "R0": "R0 damaged, no repair",
    "R1": "R1 homeostatic",
    "R2": "R2 resource budget",
    "R5": "R5 local replacement",
    "mean": "training-mean replacement (external)",
    "R5_new_random": "R5, static parameters also lost",
}
CFG = json.loads((K.ROOT / "configs/recovery/self_repair_v1.json").read_text())
load = lambda n: np.load(K.ART / f"test/{n}.npz")  # noqa: E731
FR = [0.0, *CFG["fractions"]]


def finish(fig, name):
    for ax in fig.axes:
        if ax.get_label() != "<colorbar>" and ax.axison:
            ax.spines[["top", "right"]].set_visible(False)
    d = K.ART / "figures"
    d.mkdir(exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(d / f"{name}.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def grid(ax, ylab="sign accuracy (%)"):
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylab)
    ax.axhline(50, color="#bbbbbb", lw=1, ls=":")


def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    t = np.linspace(0, 2 * np.pi, 8)[:-1] + 0.3
    xy = np.c_[np.cos(t), np.sin(t)]
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 4, (7, 7))
    for ax, k, title in zip(
        axes,
        range(3),
        (
            "Encoding: flux writes\nconductances",
            "Damage: a compartment and\nits connections are lost",
            "R5: the same compartment\nrestarts from its neighbours",
        ),
        strict=True,
    ):
        for i in range(7):
            for j in range(i):
                hit = 2 in (i, j)
                if hit and k == 1:
                    ax.plot(*xy[[i, j]].T, ":", color="#cccccc", lw=1)
                else:
                    ax.plot(
                        *xy[[i, j]].T,
                        color="#f47230" if hit and k == 2 else "#257de0",
                        lw=1.8 if hit and k == 2 else w[i, j],
                        alpha=0.55,
                    )
        for i in range(7):
            c = "#257de0" if i != 2 or k == 0 else ("white" if k == 1 else "#f47230")
            ax.plot(
                *xy[i],
                "o",
                ms=24,
                color=c,
                mec="#999999" if i == 2 and k == 1 else "white",
                mew=1.5,
            )
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("Conceptual diagram (not data). Line width = conductance", fontsize=10)
    finish(fig, "fig1_schematic")


def fig2():
    z = load("A")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    d = CFG["forgetting_delays"]
    for m, c in COL.items():
        ax.plot(
            d,
            [100 * np.mean([z[f"{m}|{s}|{q}"][0] for s in K.SEEDS]) for q in d],
            "o-",
            color=c,
            label=LAB[m],
            ms=4,
        )
    ax.axvspan(0, 20, color="#f2f2f2", zorder=0)
    ax.set_xlabel("blank steps between storage and query (shaded: trained range)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Natural forgetting, intact networks (mean of 3 seeds)", fontsize=10)
    grid(ax)
    finish(fig, "fig2_forgetting")


def fig34():
    z = load("B")
    for n, i, lab in (
        ("fig3_nodes", 4, "fraction of computational units removed"),
        ("fig4_states", 5, "fraction of dynamic states removed"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
        for ax, arm, t in zip(
            axes,
            ("R0", "repair"),
            ("Damaged, no repair", "After replacement (R5 / static restart)"),
            strict=True,
        ):
            for m, c in COL.items():
                a = arm if arm == "R0" else ("R5" if m == "P2_x" else "static")
                v = np.array([np.mean([z[f"{m}|{s}|{f}|{a}"] for s in K.SEEDS], 0) for f in FR])
                o = np.argsort(v[:, i])
                ax.plot(v[o, i], 100 * v[o, 1], "o-", color=c, ms=4, label=LAB[m])
            ax.set_xlabel(lab)
            ax.set_title(t + ", 10 steps later", fontsize=10)
            grid(ax)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        finish(fig, n)


def fig5():
    c = json.loads((K.ART / "analysis_c.json").read_text())
    q = c["curves"]["P2_x"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(8)
    for a, (col, ls) in ARM.items():
        y = q["R0"]["intact"] if a == "intact" else q[a]["acc"]
        axes[0].plot(x, y, ls, marker="o", ms=4, color=col, label=NAME[a])
    axes[0].set_title("Physarum Hill, 2 of 10 nodes lost (35 % of states)", fontsize=10)
    for m in ("P2_x", "fwp", "hebbian", "gru_params"):
        axes[1].plot(
            x,
            c["curves"][m]["R0"]["acc"],
            "-",
            marker="o",
            ms=4,
            color=COL[m],
            label=f"{LAB[m]}, no repair",
        )
    axes[1].plot(
        x,
        q["R5"]["acc"],
        "--",
        marker="o",
        ms=4,
        color=COL["P2_x"],
        label="Physarum Hill, repaired (R5)",
    )
    axes[1].set_title("Repaired Physarum against unrepaired controls", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, c["times"])
        ax.set_xlabel("autonomous recovery steps")
        grid(ax)
        ax.set_ylim(48, 96)
        ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    finish(fig, "fig5_recovery")


def fig6():
    z, b = load("target"), load("B")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    sty = {
        "conductance": "#257de0",
        "flux": "#00b894",
        "importance": "#f47230",
        "least_important": "#b9a7e8",
    }
    for ax, arm in zip(axes, ("R0", "R5"), strict=True):
        ax.plot(
            (1, 2, 3, 5),
            [
                100 * np.mean([b[f"P2_x|{s}|{f}|{arm}"][1] for s in K.SEEDS])
                for f in (0.1, 0.2, 0.3, 0.5)
            ],
            "o--",
            color="#444444",
            label="random",
        )
        for c, col in sty.items():
            ax.plot(
                (1, 2, 3, 5),
                [
                    100 * np.mean([z[f"{s}|{c}|{k}|{arm}"][1] for s in K.SEEDS])
                    for k in (1, 2, 3, 5)
                ],
                "o-",
                color=col,
                ms=4,
                label=c.replace("_", " "),
            )
        ax.set_title(NAME[arm] + ", 10 steps", fontsize=10)
        ax.set_xlabel("nodes removed (of 10)")
        grid(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, "fig6_targeted")


def fig7():
    import arms as A

    net = K.Net("P2_x", 0)
    aux = A.calibration(net)
    u, _ = K.episodes("test", 1, seed=1)
    s = K.encode(net, u)
    m = np.ones((1, 10), np.float32)
    m[0, [2, 6]] = 0
    blank = np.zeros((1, 10, K.N_IN), np.float32)
    full = np.ones((1, 10), np.float32)
    e = net.edges
    st0, _ = A.R5(net.core, {k: v[0] for k, v in s.items()}, np.asarray(m[0]), aux)
    ds = [
        ("before damage", s["D"][0]), ("damaged", s["D"][0] * m[0][e[:, 0]] * m[0][e[:, 1]]),
        ("damaged + 10 steps (R0)", K.play(net, s, m, blank, aux=aux)[0]["D"][0, 0]),
        ("replaced (R5)", st0["D"]), ("replaced + 10 steps", K.play(net, s, m, blank, A.R5, aux=aux)[0]["D"][0, 0]),  # noqa: E501
        ("intact + 10 steps", K.play(net, s, full, blank, aux=aux)[0]["D"][0, 0]),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 6, figsize=(15, 3))
    top = max(float(np.max(d)) for _, d in ds)
    for ax, (t, d) in zip(axes, ds, strict=True):
        w = np.full((10, 10), np.nan)
        w[e[:, 0], e[:, 1]] = w[e[:, 1], e[:, 0]] = np.asarray(d)
        im = ax.imshow(w, cmap="Blues", vmin=0, vmax=top)
        ax.set_title(t, fontsize=9)
        ax.set_xticks([2, 6])
        ax.set_yticks([2, 6])
    fig.colorbar(im, ax=axes, label="conductance", shrink=0.8)
    fig.suptitle("One test episode, seed 0; nodes 2 and 6 removed", fontsize=10, y=1.04)
    finish(fig, "fig7_conductances")


def fig8():
    c = json.loads((K.ART / "analysis_c.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4.4))
    off = {
        "P2_x|R0": (6, -4),
        "P2_x|R5": (6, 4),
        "P2_x|R6": (6, -10),
        "P2_x|R1": (6, -10),
        "fwp|static": (-6, 7),
        "fwp|R0": (6, -3),
        "hebbian|R0": (6, 2),
        "hebbian|static": (6, -10),
        "lstm|R0": (-22, 9),
        "gru_params|R0": (8, -8),
        "lstm|static": (6, 3),
    }
    for k, t in c["cost_us"].items():
        m, a = k.split("|")
        if m not in COL:
            continue
        y = c["curves"][m][a]["acc"][4]
        ax.plot(t, y, "o" if a == "R0" else "D", color=COL[m], ms=7)
        if m == "P2_x" or a == "R0":
            ax.annotate(
                f"{LAB[m]} {a}" if a == "R0" else a,
                (t, y),
                xytext=off.get(k, (6, 3)),
                textcoords="offset points",
                fontsize=7.5,
            )
    ax.set_xscale("log")
    ax.set_xlim(0.07, 8)
    ax.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("time per step and sequence (us); circle = unrepaired, diamond = repaired")
    ax.set_title("Accuracy 10 steps after damage against cost", fontsize=10)
    grid(ax)
    ax.set_ylim(70, 99)
    finish(fig, "fig8_cost")


def fig9():
    z = load("E")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    bars = [
        ("P2_x", "intact"),
        ("P2_x", "R0"),
        ("P2_x", "R5"),
        ("hebbian", "intact"),
        ("hebbian", "R0"),
        ("fwp", "intact"),
        ("fwp", "R0"),
    ]
    x = np.arange(len(bars))
    task = np.array([100 * np.mean([z[f"{m}|{s}|{a}|tasks"] for s in K.SEEDS], 0) for m, a in bars])
    for j, (l, c) in enumerate(
        (
            ("old associations", "#0e3d7e"),
            ("new associations, learned after damage", "#2370cd"),
            ("old associations after new learning", "#84b9f3"),
        )
    ):
        axes[0].bar(x + 0.27 * (j - 1), task[:, j], 0.25, color=c, label=l)
    dec = [100 * np.mean([z[f"{m}|{s}|{a}|decoder"].mean() for s in K.SEEDS]) for m, a in bars]
    axes[1].bar(x - 0.2, task[:, 0], 0.38, color="#0e3d7e", label="original readout")
    axes[1].bar(x + 0.2, dec, 0.38, color="#f47230", label="separate decoder on surviving states")
    for ax, t in zip(
        axes, ("Old memory and new learning", "Is the information still there?"), strict=True
    ):
        ax.set_xticks(x, [f"{'Physarum' if m == 'P2_x' else m}\n{a}" for m, a in bars], fontsize=8)
        ax.set_title(t, fontsize=10)
        grid(ax)
        ax.set_ylim(45, 112)
        ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    fig.tight_layout()
    finish(fig, "fig9_old_new")


if __name__ == "__main__":
    for f in (fig1, fig2, fig34, fig5, fig6, fig7, fig8, fig9):
        f()
