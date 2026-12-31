# ruff: noqa: E501  (figure text)
"""Architecture diagrams and one worked forward calculation on a training trace (E0)."""

from __future__ import annotations

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from birn.electrochem import data as D  # noqa: E402
from birn.electrochem import states as S  # noqa: E402
from birn.electrochem import voltage as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/electrochem/electrochem-v1"
C = {"in": "#dce9fb", "state": "#fde3d3", "fit": "#d5f2ea", "out": "#e9e9e9"}


def box(ax, x, y, w, h, text, kind, fs=8.2):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=C[kind], ec="#555555", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, ls="-"):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#555555", "lw": 1.1, "ls": ls})


def fig_flow():
    fig, ax = plt.subplots(figsize=(14, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.axis("off")
    box(
        ax,
        0,
        50,
        17,
        12,
        "MEASURED INPUT\ncurrent I(t) [mA], time t [s]\nup to the present sample",
        "in",
    )
    box(
        ax,
        0,
        24,
        17,
        14,
        "KNOWN METADATA\nage a, charge C-rate,\ndesign group G1-G4,\nnominal charge $Q_0$ [mAh]",
        "in",
    )
    box(ax, 21, 50, 18, 12, "CHARGE BALANCE\n$u=-I/Q_0$ [1/h]\n$x=\\int u\\,dt$ [-]", "state")
    box(
        ax,
        21,
        24,
        18,
        14,
        "INVENTORY AND CLOCK\n$q=\\exp(w\\cdot m)$ [-]\n9 trainable weights\n(q = 1 in fixed models)",
        "fit",
    )
    y = [60, 47, 34, 21, 8]
    txt = [
        "E0  ELECTROCHEMICAL BATCH REACTOR\n$z=1-x/q$ ;  surface $U_{eff}(z,a,p)$\n$\\eta=\\frac{2RT}{F}asinh\\frac{u}{2u_0}+\\rho u$ [V];  $u_0,\\rho$ trainable",
        "B  PARALLEL BATCH VESSELS (3 states)\n$db/dh=-k\\,u\\,b$ ,  $b(0)=1$\nk trainable in [0.05, 20]",
        "C  THREE PARALLEL CSTRs (3 states)\n$dC/dh=(u-C)/\\tau$ ,  $C(0)=0$\n$\\tau$ trainable in [0.005, 1] h",
        "S  THREE CSTRs IN SERIES (3 states)\n$dC_j/dh=(C_{j-1}-C_j)/\\tau$\none $\\tau$ trainable in [0.005, 1] h",
        "P  PLUG FLOW AS N = 4, 8, 16 TANKS\nfixed total residence time,\n3 taps read out; $\\tau_{tot}$ trainable",
    ]
    for yy, t in zip(y, txt, strict=True):
        box(ax, 44, yy, 26, 10.5, t, "state", 7.8)
        arrow(ax, (39, 56), (44, yy + 6.5))
        arrow(ax, (39, 31), (44, yy + 3.5), "--")
        arrow(ax, (70, yy + 5.2), (75, 38))
    arrow(ax, (17, 56), (21, 56))
    arrow(ax, (17, 31), (21, 31))
    box(
        ax,
        75,
        28,
        13,
        20,
        "LINEAR HEAD\nridge, closed form\n$\\hat V=c\\cdot\\phi-\\eta$\n\n8 to 22\ncoefficients\n(99 with\ninteractions)",
        "fit",
    )
    arrow(ax, (88, 38), (91, 38))
    box(ax, 91, 30, 9, 16, "TARGET\nterminal\nvoltage\nV(t) [V]", "out")
    box(
        ax,
        75,
        8,
        25,
        13,
        "NONREACTOR CONTROLS\nsame causal inputs: ridge, splines, matched\nbasis with equal parameters, MLP, GRU",
        "in",
        7.8,
    )
    for i, (k, t) in enumerate(
        (
            ("in", "measured or known"),
            ("state", "internal state"),
            ("fit", "fitted parameters"),
            ("out", "prediction target, never an input"),
        )
    ):
        ax.add_patch(plt.Rectangle((1 + 25 * i, 1), 2, 2, fc=C[k], ec="#555555"))
        ax.text(4 + 25 * i, 2, t, va="center", fontsize=8.5)
    ax.set_title(
        "BIRN electrochemical reactors: branches are competing models, evaluated separately, then in hybrids (E0 + B + C + S)",
        fontsize=11,
    )
    save(fig, "fig1_architecture")


def save(fig, name):
    d = ART / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(d / f"{name}.{e}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_roles():
    rows = [
        ("I, t", "mA, s", "measured input", "u = -I/Q0, trapezoid integral", "0", "yes"),
        ("x", "-", "state", "nominal throughput: charge delivered / Q0", "0", "yes (units check)"),
        (
            "n = n0 (1 - x)",
            "mol e-",
            "state",
            "n0 = 3.6 Q0 / F, dn/dt = -Id/F",
            "0",
            "yes, nominal inventory",
        ),
        (
            "q(p, a)",
            "-",
            "trainable",
            "transferable / nominal charge = exp(w.m)",
            "9",
            "effective capacity ratio",
        ),
        (
            "U_eff(z, a, p)",
            "V",
            "fitted surface",
            "13 basis functions",
            "13",
            "no: OCV and offsets confounded",
        ),
        (
            "u0, rho",
            "1/h, V h",
            "trainable",
            "Butler-Volmer + ohmic loss",
            "2",
            "not identifiable at one rate",
        ),
        ("b1..b3 (B)", "-", "state", "exp(-k x)", "3 (k)", "no: computational analogue"),
        (
            "C1..C3 (C)",
            "-",
            "state",
            "first-order mixing",
            "3 (tau, h)",
            "no: computational analogue",
        ),
        ("S1..S3 (S)", "-", "state", "tanks in series", "1 (tau, h)", "no: computational analogue"),
        (
            "P taps",
            "-",
            "state",
            "N tanks, tau = tau_tot / N",
            "1 (tau_tot, h)",
            "no: not a flow channel",
        ),
        (
            "c",
            "V per feature",
            "fitted head",
            "ridge, equal weight per trace",
            "8 to 22 (99 with interactions)",
            "no",
        ),
        ("V", "V", "target", "scored in mV", "-", "yes"),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.axis("off")
    t = ax.table(
        rows,
        colLabels=[
            "quantity",
            "unit",
            "role",
            "equation",
            "trainable numbers",
            "physical meaning?",
        ],
        loc="center",
        cellLoc="left",
        colWidths=[0.12, 0.09, 0.12, 0.3, 0.13, 0.24],
    )
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.55)
    col = {
        "measured input": "in",
        "state": "state",
        "trainable": "fit",
        "fitted surface": "fit",
        "fitted head": "fit",
        "target": "out",
    }
    for i, r in enumerate(rows, 1):
        for j in range(6):
            t[i, j].set_facecolor(C[col[r[2]]])
            t[i, j].set_edgecolor("white")
    ax.set_title("Role of every quantity", fontsize=11)
    save(fig, "fig2_roles")


def forward():
    root = ROOT / "data/raw/electrochem/data"
    cells = D.load_cells(root)
    tr = {k: v for k, v in D.load_discharge(root, ("train",)).items()}
    b = D.make_batch(tr, cells)
    m = V.fit(V.Spec("e0", kinetics="fixed"), b)
    key = ("G2-Cell2", 100)
    i, k = b["keys"].index(key), 60
    phi, loss = V.features(m["spec"], {}, {q: np.asarray(b[q][i]) for q in V.FIELDS})
    phi, eta = np.asarray(phi)[k], float(S.charge_transfer_loss(b["u"][i, k], 1.0))
    out = {
        "trace": key, "sample": k + 1, "elapsed_s": tr[key][k, 0], "I_mA": tr[key][k, 1],
        "Q0_mAh": float(cells[key[0]]["Qnom_mAh"]), "u_per_h": b["u"][i, k], "x": b["x"][i, k],
        "z": 1 - b["x"][i, k], "moles_removed": b["x"][i, k] * 3.6 * 1000 / S.F,
        "U_eff_V": float(phi @ m["coef"]), "eta_ct_V": eta, "rho_u_V": 0.02 * b["u"][i, k],
        "V_pred": float(phi @ m["coef"] - loss[k]), "V_meas": tr[key][k, 2],
    }  # fmt: skip
    out["error_mV"] = 1000 * (out["V_pred"] - out["V_meas"])
    (ART / "forward_example.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    fig_flow()
    fig_roles()
    forward()
