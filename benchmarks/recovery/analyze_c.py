"""Registered comparisons of experiment C."""

import json

import core as K
import numpy as np
from stats import paired

SEEDS = (0, 1, 2)


def main():
    z = np.load(K.ART / "test/C.npz")
    cost = np.load(K.ART / "test/cost.npz")
    get = lambda m, a, w="acc": np.stack([z[f"{m}|{s}|{a}|{w}"] for s in SEEDS])  # noqa: E731
    t = [0, 1, 2, 5, 10, 20, 50, 100]
    out = {"times": t, "curves": {}, "primary": {}, "cost_us": {k: float(cost[k]) for k in cost}}
    for m in ("P2_x", "P2_linear_lr03", "gru_params", "gru_states", "lstm", "hebbian", "fwp"):
        arms = sorted({k.split("|")[2] for k in z if k.startswith(m + "|") and k.count("|") == 3})
        out["curves"][m] = {}
        for a in arms:
            c, i = get(m, a), get(m, a, "intact")
            out["curves"][m][a] = {
                "acc": (100 * c.mean((0, 2, 3))).tolist(),
                "mse": get(m, a, "mse").mean((0, 2, 3)).tolist(),
                "acc_seed": (100 * c.mean((2, 3))).tolist(),
                "intact": (100 * i.mean((0, 2))).tolist(),
            }
        out["curves"][m]["severity"] = z[f"{m}|0|severity"].tolist()
        print(m, "severity units/states/conn", np.round(out["curves"][m]["severity"], 2))
        for a in arms:
            q = out["curves"][m][a]
            print(f"  {a:14s} {np.round(q['acc'], 1)}  intact {np.round(q['intact'], 1)}")
    c = lambda m, a, k: get(m, a)[:, k]  # noqa: E731
    pairs = [
        ("P2_x", a, "P2_x", "R0") for a in out["curves"]["P2_x"] if a not in ("R0", "severity")
    ]
    pairs += [("P2_x", "R5", "P2_x", "mean"), ("P2_linear_lr03", "R5", "P2_linear_lr03", "R0")]
    for m in ("gru_params", "gru_states", "lstm", "hebbian", "fwp"):
        pairs += [(m, "static", m, "R0"), (m, "mean", m, "R0")]
    for ma, a, mb, b in pairs:
        out["primary"][f"{ma}:{a} - {b}"] = r = paired(c(ma, a, 4), c(mb, b, 4), n=1500)
        print(
            f"{ma}:{a} - {b}  {r['diff']:+.1f} {np.round(r['ci'], 1)} seeds {np.round(r['by_seed'], 1)}"  # noqa: E501
        )
    for a in ("R0", "R2", "R5", "mean", "R5_static"):
        rises = paired(c("P2_x", a, 4), c("P2_x", a, 0), n=1500)
        out["primary"][f"rise {a} t10 - t0"] = rises
        print("rise 0->10", a, round(rises["diff"], 2), np.round(rises["ci"], 2))
    for m in ("P2_x", "hebbian", "fwp", "gru_params"):
        print("cost", {k: round(float(cost[k]), 2) for k in cost if k.startswith(m + "|")})
    (K.ART / "analysis_c.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
