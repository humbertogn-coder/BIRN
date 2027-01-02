# ruff: noqa: E501
"""+25-cycle capacity forecast. ``valid`` selects; ``test`` scores the frozen choice once.

python benchmarks/electrochem/capacity_run.py {valid,test}
"""

import json
import sys
import time

import common as C
import numpy as np

from birn.electrochem import capacity as Q
from birn.electrochem import data as D

CC = C.CFG["capacity"]
SEL = C.ART / "capacity_selection.json"


def meta(cell, chem):
    if chem == "NMC":
        return np.array(
            [float(cell["CC_charge_C"]), *(float(cell["group"] == g) for g in D.GROUPS)]
        )
    return np.array([float(cell["discharge_C"]), float(cell["S_mg_cm2"])])


def ratio(series, o):
    """Mean discharge / charge capacity over the last ten history cycles (NMC only)."""
    r = [series["q"][c] / series["chg"][c] for c in range(o - 9, o + 1) if c in series["chg"]]
    return np.mean(r) if r else 1.0


def rows(chem, series, cells, single, drop_flags=False):
    out = {
        k: []
        for k in ("cell", "q", "y", "w", "meta", "ref", "last", "target", "raw", "ratio", "flag")
    }
    for c, s in series.items():
        first = CC[chem]["first"]
        win = D.windows(
            s, first, CC[chem]["origin"] if single else None, drop=s["flag"] if drop_flags else ()
        )
        for h, target, o in win:
            ref = np.median(h[:5])
            touched = any(k in s["flag"] for k in (*range(o - 19, o + 1), o + 25))
            vals = (
                c,
                h / ref,
                (target - h[-1]) / ref,
                1 / len(win),
                meta(cells[c], chem),
                ref,
                h[-1],
                target,
                h,
                ratio(s, o) if chem == "NMC" else 1.0,
                touched,
            )
            for k, v in zip(out, vals, strict=True):
                out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def simple(name, r):
    if name == "persistence":
        return np.zeros(len(r["y"]))
    n = np.arange(-9, 1)
    return (
        np.array([np.polyval(np.polyfit(n, h[-10:], 1), 25) - h[-1] for h in r["raw"]]) / r["ref"]
    )


def learned(name, tr, lam, seed):
    m = tr["meta"]
    if name == "gru":
        fit = Q.fit_gru(tr["q"], m, tr["y"], tr["w"], seed=seed, steps=CC["gru_steps"])
        return lambda r: Q.gru_predict(fit, r["q"], r["meta"])
    if name == "ridge_ratio":
        ext = lambda r: np.c_[r["meta"], r["ratio"]]  # noqa: E731
        fit = Q.fit_linear("ridge_lags", tr["q"], ext(tr), tr["y"], tr["w"], lam)
        return lambda r: Q.linear_predict(fit, r["q"], ext(r))
    fit = Q.fit_linear(name, tr["q"], m, tr["y"], tr["w"], lam, seed)
    f = lambda r: Q.linear_predict(fit, r["q"], r["meta"])  # noqa: E731
    f.theta = np.asarray(fit["theta"])
    return f


def loco_lambda(name, tr):
    """Leave one training cell out; cells weigh equally."""
    score = {}
    for lam in CC["lambda_grid"]:
        e = []
        for c in np.unique(tr["cell"]):
            k = tr["cell"] == c
            f = learned(name, {q: v[~k] for q, v in tr.items()}, lam, 0)
            te = {q: v[k] for q, v in tr.items()}
            e.append(np.mean(abs(f(te) - te["y"])))
        score[lam] = float(np.mean(e))
    return min(score, key=score.get), score


def main():
    split = sys.argv[1]
    sel = json.loads(SEL.read_text()) if split == "test" else {}
    path = C.ART / f"capacity_{split}.json"
    if split == "test" and path.exists():
        raise SystemExit("test already scored")
    cells, out = D.load_cells(C.DATA), {}
    for chem in ("NMC", "LiS"):
        train = D.load_capacity(C.DATA, chem, ("train",))
        tr = rows(chem, train, cells, False)
        clean = rows(chem, train, cells, False, True)
        te = rows(chem, D.load_capacity(C.DATA, chem, (split,)), cells, True)
        print(
            chem,
            "training windows",
            len(tr["y"]),
            "without flags",
            len(clean["y"]),
            "eval cells",
            len(te["y"]),
            "flagged eval windows",
            te["cell"][te["flag"]].tolist(),
        )
        names = ["persistence", "trend", *Q.KINDS, "gru"] + (
            ["ridge_ratio"] if chem == "NMC" else []
        )
        for name in names:
            t0, info = time.process_time(), {}
            if name in ("persistence", "trend"):
                preds = [simple(name, te)]
            else:
                lam = None
                if name != "gru":
                    if split == "valid":
                        lam, info["loco"] = loco_lambda(name, tr)
                        sel.setdefault(chem, {})[name] = lam
                    lam = sel[chem][name]
                seeds = C.CFG["seeds"] if name in ("gru", "reactor_learned") else [0]
                fs = [learned(name, tr, lam, s) for s in seeds]
                preds = [f(te) for f in fs]
                info |= {"lambda": lam}
                if name == "reactor_learned":
                    info["theta"] = [f.theta.tolist() for f in fs]
                if chem == "NMC":
                    q = [abs(learned(name, clean, lam, s)(te) - te["y"]) for s in seeds]
                    info["noflag_pp"] = float(100 * np.mean(q))
            err = np.mean([abs(p - te["y"]) for p in preds], 0)
            out[f"{chem}|{name}"] = info | {
                "cells": te["cell"].tolist(), "observed": te["target"].tolist(), "last": te["last"].tolist(),
                "predicted": [(te["last"] + p * te["ref"]).tolist() for p in preds],
                "error_pp": (100 * err).tolist(), "error_unit": (err * te["ref"]).tolist(),
                "mean_pp": float(100 * err.mean()), "median_pp": float(100 * np.median(err)), "cpu_s": time.process_time() - t0,
            }  # fmt: skip
            print(
                f"  {name:16s} mean {100 * err.mean():7.3f} median {100 * np.median(err):7.3f} pp",
                np.round(100 * err, 2),
                info.get("lambda"),
                round(info.get("noflag_pp", np.nan), 3),
            )
    if split == "valid":
        for chem in ("NMC", "LiS"):
            non = [k for k in out if k.startswith(chem) and "reactor" not in k]
            sel[chem]["comparator"] = min(non, key=lambda k: out[k]["mean_pp"]).split("|")[1]
        SEL.write_text(json.dumps(sel, indent=1))
        print(sel)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
