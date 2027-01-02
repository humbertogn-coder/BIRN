"""Loading and auditing of the offline tables. Test labels are only returned on request."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

__all__ = [
    "GROUPS",
    "load_capacity",
    "load_cells",
    "load_discharge",
    "make_batch",
    "metadata",
    "windows",
]

GROUPS = ("G2", "G3", "G4")


def _read(root, name):
    with (Path(root) / f"{name}.csv").open(encoding="utf-8-sig", newline="") as fh:
        yield from csv.DictReader(fh)


def load_cells(root):
    cells = {r["cell_id"]: r for r in _read(root, "Cells")}
    if len(cells) != 36:
        raise ValueError("expected 36 unique cells")
    return cells


def load_discharge(root, splits=("train", "valid")):
    """``{(cell, cycle): array(t_s, I_mA, V)}`` for the requested splits, with audits."""
    cells, out = load_cells(root), defaultdict(list)
    for r in _read(root, "Discharge"):
        if r["split"] != cells[r["cell_id"]]["split"]:
            raise ValueError("split mismatch between tables")
        if r["split"] in splits:
            out[r["cell_id"], int(r["cycle"])].append(
                [float(r[k]) for k in ("elapsed_s", "I_mA", "V_V")]
            )
    out = {k: np.array(v) for k, v in out.items()}
    for k, v in out.items():
        ok = np.isfinite(v).all() and v[0, 0] == 0 and (np.diff(v[:, 0]) > 0).all()
        if not (ok and (v[:, 1] < 0).all()):
            raise ValueError(f"bad trace {k}")
    return out


def load_capacity(root, name, splits=("train", "valid")):
    """``{cell: {"q": {cycle: value}, "flag": set, "chg": {cycle: value}}}``; blanks stay absent."""
    field = {"NMC": "Qdis_mAh", "LiS": "Qdis_mAh_gS"}[name]
    cells, out = load_cells(root), {}
    for r in _read(root, name):
        if r["split"] != cells[r["cell_id"]]["split"]:
            raise ValueError("split mismatch between tables")
        if r["split"] not in splits:
            continue
        d = out.setdefault(r["cell_id"], {"q": {}, "flag": set(), "chg": {}})
        c = int(r["cycle"])
        if r[field]:
            d["q"][c] = float(r[field])
        if name == "NMC":
            if r["Qchg_mAh"] and float(r["Qchg_mAh"]) > 0:
                d["chg"][c] = float(r["Qchg_mAh"])
            if r["status"] == "check_ratio":
                d["flag"].add(c)
    return out


def metadata(cell, cycle):
    """Known before the discharge: 1, age, charge C-rate, design-group indicators."""
    g = [float(cell["group"] == k) for k in GROUPS]
    return np.array([1.0, (cycle - 20) / 230, float(cell["CC_charge_C"]), *g])


def make_batch(traces, cells, keys=None, length=None):
    """Padded arrays. ``dt`` is zero after the end of a trace, so states simply hold."""
    keys = list(traces) if keys is None else keys
    n = length or max(len(traces[k]) for k in keys)
    b = {k: np.zeros((len(keys), n)) for k in ("t", "dt", "u", "feed", "x", "v", "mask")}
    for i, k in enumerate(keys):
        t, cur, v = traces[k].T
        m = len(t)
        u = -cur / float(cells[k[0]]["Qnom_mAh"])  # 1/h, positive on discharge
        dt = np.diff(t, prepend=0) / 3600
        feed = (u + np.r_[u[0], u[:-1]]) / 2  # trapezoid: uses the present sample only
        for name, val in (("t", t / 3600), ("dt", dt), ("u", u), ("feed", feed), ("v", v)):
            b[name][i, :m] = val
            b[name][i, m:] = 0 if name == "dt" else val[-1]
        x = np.cumsum(dt * feed)
        b["x"][i, :m], b["x"][i, m:], b["mask"][i, :m] = x, x[-1], 1
    b["meta"] = np.stack([metadata(cells[c], j) for c, j in keys])
    b["w"] = b["mask"] / b["mask"].sum(1, keepdims=True)
    b["keys"] = keys
    return b


def windows(series, first, last_origin=None, step=5, history=20, horizon=25, drop=()):
    """Rolling (history, target, origin) with consecutive finite values only."""
    out, q = [], series["q"]
    end = max(q) if last_origin is None else last_origin
    for o in range(first + history - 1, end + 1, step):
        span = range(o - history + 1, o + 1)
        if o + horizon not in q or any(c not in q for c in span):
            continue
        if any(c in drop for c in (*span, o + horizon)):
            continue
        out.append((np.array([q[c] for c in span]), q[o + horizon], o))
    return out
