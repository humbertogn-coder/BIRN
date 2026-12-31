# ruff: noqa: E501  (figure text)
"""Tables, cost profile and figures from stored results. No model is fitted or selected here."""

import csv
import json
import subprocess
import sys
import time

import common as C
import matplotlib
import numpy as np
from diagnostics import load

from birn.electrochem import data as D
from birn.electrochem import voltage as V
from birn.provenance import run_metadata

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt

COL = {"reactor": "#f47230", "control": "#257de0", "neural": "#00b894", "ref": "#8c8c8c"}
T = json.loads((C.ART / "voltage_test.json").read_text())
SHOW = (
    "gru8",
    "spline_cross",
    "H1_inventory",
    "mlp216",
    "E1_matched16_scaled",
    "E1_inventory",
    "BIRN_cross",
    "H_learned",
    "E0_matched18",
    "H_fixed",
    "E0",
    "BIRN_BCS",
    "P8_learned",
    "B_learned",
    "S_learned",
    "C_learned",
    "linear_time",
)


def kind(n):
    if n in C.NEURAL:
        return "neural"
    if "matched" in n or n.startswith(("spline", "linear")):
        return "control"
    return "ref" if n == "E0" else "reactor"


def save(fig, name):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(C.ART / f"figures/{name}.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def legend(ax, loc="lower right"):
    lab = {
        "reactor": "reactor model",
        "control": "nonreactor / matched basis",
        "neural": "neural network",
        "ref": "E0 reference",
    }
    ax.legend(
        [plt.Line2D([], [], marker="o", ls="", color=c) for c in COL.values()],
        [lab[k] for k in COL],
        frameon=False,
        fontsize=8,
        loc=loc,
    )


def errors():
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, n in enumerate(SHOW):
        r = T["models"][n]
        ax.plot(
            [v[0] for v in r["cells"].values()], [i] * 6, "o", color=COL[kind(n)], ms=5, alpha=0.5
        )
        ax.plot(r["MAE"], i, "|", color=COL[kind(n)], ms=18, mew=3)
    ax.set_yticks(range(len(SHOW)), SHOW, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("test voltage MAE (mV): six cells (dots) and macro mean (bar)")
    ax.set_title("Unseen Li metal-NMC811 cells", fontsize=10)
    legend(ax, "upper right")
    save(fig, "fig3_test_errors")


def traces(te, p):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), height_ratios=[2, 1], sharex=True)
    pick = [
        te["keys"].index(k)
        for k in (("G1-Cell3", 20), ("G1-Cell3", 250), ("G3-Cell3", 20), ("G3-Cell3", 250))
    ]
    sty = {"E0": "ref", "H1_inventory": "reactor", "gru8": "neural"}
    for j, i in enumerate(pick):
        n = int(te["mask"][i].sum())
        t = te["t"][i, :n] * 60
        axes[0, j].plot(t, te["v"][i, :n], color="black", lw=2.4, label="measured")
        for m, c in sty.items():
            axes[0, j].plot(t, p[f"{m}|0"][i, :n], color=COL[c], lw=1.4, label=m)
            axes[1, j].plot(t, 1000 * (p[f"{m}|0"][i, :n] - te["v"][i, :n]), color=COL[c], lw=1.2)
        axes[0, j].set_title(f"{te['keys'][i][0]}, cycle {te['keys'][i][1]}", fontsize=10)
        axes[1, j].set_ylim(-250, 250)
        axes[1, j].set_xlabel("time (min)")
    axes[0, 0].set_ylabel("voltage (V)")
    axes[1, 0].set_ylabel("predicted - measured (mV)\n(clipped at 250)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "fig4_traces")


def residuals(te, p):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    f = np.where(te["mask"] > 0, te["t"] / te["t"].max(1, keepdims=True), np.nan)
    edges = np.linspace(0, 1, 21)
    for m, c in (
        ("E0", "ref"),
        ("E1_inventory", "control"),
        ("H1_inventory", "reactor"),
        ("gru8", "neural"),
    ):
        e = 1000 * abs(p[f"{m}|0"] - te["v"])
        y = [e[(f >= a) & (f <= b)].mean() for a, b in itertools.pairwise(edges)]
        ax.plot((edges[1:] + edges[:-1]) / 2, y, "o-", ms=3, color=COL[c], label=m)
    ax.set_yscale("log")
    ax.set_xlabel("fraction of measured discharge time (used for scoring only)")
    ax.set_ylabel("mean absolute error (mV)")
    ax.set_title(
        "The error is in the knee, where unknown cell capacity decides the timing", fontsize=10
    )
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig5_error_vs_time")


def capacity():
    v, t = (json.loads((C.ART / f"capacity_{s}.json").read_text()) for s in ("valid", "test"))
    names = {
        "NMC": [
            "persistence",
            "trend",
            "ridge_lags",
            "ridge_ratio",
            "matched_poly",
            "gru",
            "reactor_fixed",
            "reactor_learned",
        ],
        "LiS": [
            "persistence",
            "trend",
            "ridge_lags",
            "matched_poly",
            "gru",
            "reactor_fixed",
            "reactor_learned",
        ],
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, chem in zip(axes, names, strict=True):
        for i, n in enumerate(names[chem]):
            r = t[f"{chem}|{n}"]
            c = COL["reactor" if "reactor" in n else "neural" if n == "gru" else "control"]
            ax.plot(r["error_pp"], [i] * len(r["error_pp"]), "o", color=c, alpha=0.55)
            ax.plot(r["mean_pp"], i, "|", color=c, ms=18, mew=3)
        ax.set_yticks(range(len(names[chem])), names[chem], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("absolute error (percentage points of the reference)")
        ax.set_title(
            {
                "NMC": "Li metal-NMC811: cycles 2-21 to 46 (6 test cells)",
                "LiS": "Li-S: cycles 71-90 to 115 (4 test cells)",
            }[chem],
            fontsize=10,
        )
    save(fig, "fig6_capacity")
    s = D.load_capacity(C.DATA, "LiS", ("train", "valid", "test"))
    cells = D.load_cells(C.DATA)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for c, r in s.items():
        n = [k for k in sorted(r["q"]) if k <= 200]
        axes[0].plot(
            n,
            [r["q"][k] for k in n],
            color={"train": "#bbbbbb", "valid": "#f47230", "test": "#257de0"}[cells[c]["split"]],
            lw=1.3,
        )
        axes[0].annotate(
            c, (n[0], r["q"][n[0]]), xytext=(-22, 0), textcoords="offset points", fontsize=7
        )
    axes[0].axvspan(71, 90, color="#f3f3f3", zorder=0)
    axes[0].axvline(115, color="#555555", ls=":", lw=1)
    axes[0].set_xlim(60, 200)
    axes[0].set_title(
        "Measured Li-S capacity: grey train, orange validation, blue test", fontsize=10
    )
    axes[0].set_ylabel("capacity (mAh per g S)")
    q = s["B8"]["q"]
    n = [k for k in sorted(q) if k <= 130]
    axes[1].plot(n, [q[k] for k in n], color="black", label="B8 measured (validation)")
    for m, c in (("persistence", "control"), ("reactor_learned", "reactor"), ("gru", "neural")):
        r = v[f"LiS|{m}"]
        axes[1].plot(
            115,
            np.mean([x[r["cells"].index("B8")] for x in r["predicted"]]),
            "D",
            color=COL[c],
            ms=8,
            label=f"{m} forecast",
        )
    axes[1].axvspan(71, 90, color="#f3f3f3", zorder=0)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_title(
        "The activation jump (cycle 94 to 95) is not visible in the window", fontsize=10
    )
    for ax in axes:
        ax.set_xlabel("cycle")
    save(fig, "fig7_lis_activation")
    return v, t


def cost(va):
    code = "import sys;sys.path.insert(0,'.');import common as C;from diagnostics import load;from birn.electrochem import voltage as V;b,=C.batches('valid');m=load('{}')[0][0];V.predict(m,b);print(int(open('/proc/self/status').read().split('VmHWM:')[1].split()[0])/1024)"
    val, out = json.loads((C.ART / "validation_table.json").read_text()), {}
    for n in SHOW:
        m = load(n)[0][0]
        V.predict(m, va)
        t = []
        for _ in range(15):
            t0 = time.perf_counter()
            V.predict(m, va)
            t.append(time.perf_counter() - t0)
        lin, non = V.count(m)
        out[n] = {
            "linear": lin,
            "nonlinear": non,
            "fit_cpu_s": val[n]["cpu_s"],
            "infer_us_per_sample": 1e6 * np.median(t) / va["mask"].sum(),
        }
        if n in ("E0", "H1_inventory", "spline_cross", "gru8"):
            r = subprocess.run(
                [sys.executable, "-c", code.format(n)],
                cwd=C.ROOT / "benchmarks/electrochem",
                capture_output=True,
                text=True,
                check=True,
            )
            out[n]["peak_MB"] = float(r.stdout)
        print(n, {k: round(float(v), 2) for k, v in out[n].items()})
    (C.ART / "cost.json").write_text(json.dumps(out, indent=1, default=float))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    lab = (
        "gru8",
        "spline_cross",
        "H1_inventory",
        "E1_inventory",
        "E0",
        "mlp216",
        "BIRN_BCS",
        "linear_time",
        "BIRN_cross",
    )
    for n, r in out.items():
        for ax, x in ((axes[0], r["linear"] + r["nonlinear"]), (axes[1], r["fit_cpu_s"])):
            ax.plot(max(x, 0.01), T["models"][n]["MAE"], "o", color=COL[kind(n)], ms=7)
            if n in lab:
                ax.annotate(
                    n,
                    (max(x, 0.01), T["models"][n]["MAE"]),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                )
    axes[0].set_xlabel("fitted numbers (linear + nonlinear)")
    axes[1].set_xlabel("CPU time of one fit (s, compilation partly included)")
    axes[0].set_ylabel("test MAE (mV)")
    for ax in axes:
        ax.set_xscale("log")
    axes[1].set_xticks([0.3, 1, 3, 8], ["0.3", "1", "3", "8"])
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    legend(axes[1], "upper right")
    save(fig, "fig8_cost")


def tables(te, p, vcap, tcap):
    with (C.ART / "voltage_test_by_cell.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cell_id", "MAE_mV", "RMSE_mV", "final10_MAE_mV"])
        for n, r in T["models"].items():
            w.writerows([n, c, *map(float, v)] for c, v in r["cells"].items())
    with (C.ART / "voltage_test_predictions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        names = ("E0", "H1_inventory", "E1_matched16_scaled", "gru8")
        w.writerow(["cell_id", "cycle", "elapsed_s", "measured_V", *(f"{n}_V" for n in names)])
        for i, k in enumerate(te["keys"]):
            for j in range(int(te["mask"][i].sum())):
                w.writerow(
                    [
                        *k,
                        round(te["t"][i, j] * 3600),
                        te["v"][i, j],
                        *(round(float(p[f"{n}|0"][i, j]), 6) for n in names),
                    ]
                )
    with (C.ART / "capacity_by_cell.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "split",
                "chemistry",
                "model",
                "cell_id",
                "observed",
                "predicted_seed_mean",
                "abs_error_unit",
                "abs_error_pp",
            ]
        )
        for s, d in (("valid", vcap), ("test", tcap)):
            for k, r in d.items():
                q = np.mean(r["predicted"], 0)
                w.writerows(
                    [
                        s,
                        *k.split("|"),
                        c,
                        r["observed"][i],
                        q[i],
                        r["error_unit"][i],
                        r["error_pp"][i],
                    ]
                    for i, c in enumerate(r["cells"])
                )
    cells = D.load_cells(C.DATA)
    (C.ART / "split_manifest.json").write_text(
        json.dumps({c: r["split"] for c, r in cells.items()}, indent=1)
    )
    (C.ART / "environment.json").write_text(json.dumps(run_metadata(C.ROOT), indent=1, default=str))
    for chem, base in (
        ("NMC", ("ridge_ratio", "persistence", "matched_poly")),
        ("LiS", ("trend", "persistence", "matched_poly")),
    ):
        a = np.array(tcap[f"{chem}|reactor_learned"]["error_pp"])
        for n in base:
            b = np.array(tcap[f"{chem}|{n}"]["error_pp"])
            d, ci = C.bootstrap(a, b)
            print(
                chem,
                "reactor_learned -",
                n,
                round(d, 3),
                np.round(ci, 3),
                "wins",
                int((a < b).sum()),
                "lower by",
                round(1 - a.mean() / b.mean(), 3),
            )


if __name__ == "__main__":
    va, te = C.batches("valid", "test")
    p = np.load(C.ART / "voltage_test_predictions.npz")
    errors()
    traces(te, p)
    residuals(te, p)
    v, t = capacity()
    tables(te, p, v, t)
    cost(va)
