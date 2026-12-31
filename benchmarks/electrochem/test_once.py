# ruff: noqa: E501
"""Freeze the validation choice (``freeze``) and score the voltage test set once (``score``)."""

import hashlib
import json
import pickle
import sys

import common as C
import numpy as np
import validate as W

from birn.electrochem import voltage as V

SEL = C.ROOT / "configs/electrochem/electrochem_v1_selection.json"
PAIRS = {
    "V2 H_learned vs E0_matched18": ("H_learned", "E0_matched18"),
    "V2 H1_inventory vs E1_matched16_scaled": ("H1_inventory", "E1_matched16_scaled"),
    "V2 H_fixed vs E0_matched9": ("H_fixed", "E0_matched9"),
}


def freeze():
    t = W.table()
    reactor = [n for n in t if n in C.REACTOR or n in ("B_fixed", "C_fixed", "S_fixed", "H_fixed")]
    non = [n for n in t if n in C.NONREACTOR or n in C.NEURAL or n == "linear_time"]
    out = {"R": reactor[0], "N": non[0], "models": {}}
    for n, r in t.items():
        files = [f"{n}__{r['reg']:g}__s{s}.pkl" for s in range(r["seeds"])]
        sha = [
            hashlib.sha256((C.ART / "validation" / f).read_bytes()).hexdigest()[:16] for f in files
        ]
        out["models"][n] = {
            "reg": r["reg"],
            "files": files,
            "sha256_16": sha,
            "valid_MAE": r["valid_MAE"],
        }
    cap = json.loads((C.ART / "capacity_selection.json").read_text())
    SEL.write_text(json.dumps(out | {"capacity": cap}, indent=1, default=float) + "\n")
    print("R*", out["R"], "N*", out["N"], cap)


def score():
    path = C.ART / "voltage_test.json"
    if path.exists():
        raise SystemExit("test already scored")
    sel = json.loads(SEL.read_text())
    (te,) = C.batches("test")
    cut = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in te.items()}
    n_s = te["mask"].sum(1).astype(int)
    cut["mask"][np.arange(len(n_s)), n_s - 1] = 0
    out, preds = {"R": sel["R"], "N": sel["N"], "models": {}}, {}
    for n, r in sel["models"].items():
        ms = []
        for f, h in zip(r["files"], r["sha256_16"], strict=True):
            raw = (C.ART / "validation" / f).read_bytes()
            assert hashlib.sha256(raw).hexdigest()[:16] == h, f
            _, spec, m = pickle.loads(raw)
            m = m if "net" in m else m | {"spec": spec}
            p = V.predict(m, te)
            preds[f"{n}|{len(ms)}"] = p
            ms.append((V.metrics(p, te), V.metrics(p, cut)["macro"][0]))
        cells = {c: np.mean([m["cell"][c] for m, _ in ms], 0).tolist() for c in ms[0][0]["cell"]}
        mac = np.mean([m["macro"] for m, _ in ms], 0)
        out["models"][n] = {
            "MAE": mac[0], "RMSE": mac[1], "final10": mac[2], "sd": np.std([m["macro"][0] for m, _ in ms]),
            "MAE_without_last": np.mean([q for _, q in ms]), "cells": cells,
            "traces": np.mean([m["trace"] for m, _ in ms], 0).tolist(),
        }  # fmt: skip
    e = lambda n: np.array([v[0] for v in out["models"][n]["cells"].values()])  # noqa: E731

    def pair(a, b):
        d, ci = C.bootstrap(e(a), e(b))
        r = {
            "a": e(a).mean(),
            "b": e(b).mean(),
            "diff": d,
            "ci": ci,
            "wins": int((e(a) < e(b)).sum()),
        }
        return r | {"lower_by": 1 - r["a"] / r["b"]}

    prim = {f"V1 {sel['R']} vs {b}": pair(sel["R"], b) for b in ("E0", sel["N"])}
    v2 = {k: pair(*v) for k, v in PAIRS.items()}
    more = {
        "E1_inventory vs E0": pair("E1_inventory", "E0"),
        "H1_inventory vs E1_inventory": pair("H1_inventory", "E1_inventory"),
        "BIRN_cross vs spline_cross": pair("BIRN_cross", "spline_cross"),
    }
    out |= {"primary": prim | v2, "descriptive": more}
    out["V1"] = all(r["lower_by"] >= 0.1 and r["wins"] >= 4 for r in prim.values())
    out["V2"] = {
        k: bool(r["diff"] < 0 and r["wins"] >= 4 and r["ci"][1] < 0) for k, r in v2.items()
    }
    path.write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(C.ART / "voltage_test_predictions.npz", **preds)
    for n, r in sorted(out["models"].items(), key=lambda q: q[1]["MAE"]):
        print(
            f"{n:22s} {r['MAE']:.2f}±{r['sd']:.2f} RMSE {r['RMSE']:.1f} f10 {r['final10']:.0f} nolast {r['MAE_without_last']:.2f}",
            np.round([v[0] for v in r["cells"].values()], 1),
        )
    for k, r in (out["primary"] | more).items():
        print(k, {a: np.round(b, 3).tolist() for a, b in r.items()})
    print("V1", out["V1"], "V2", out["V2"])


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()
