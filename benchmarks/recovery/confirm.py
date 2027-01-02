"""Confirmation on 10 new training seeds, fresh episodes and fresh masks (primary condition),
and the damage-aware models of experiment F under the same condition.

python benchmarks/recovery/confirm.py {confirm,F}
"""

import json
import sys

import arms as A
import core as K
import numpy as np
from stats import paired


def run(name, seed, variant, ep, frac=0.2, arms=None, n=1024):
    net = K.Net(name, seed, variant)
    aux = A.calibration(net)
    u, y = K.episodes("test", n, seed=ep)
    s = K.encode(net, u)
    k = max(1, round(frac * net.units))
    m = A.masks(net, k, 20, 500 + seed)
    table = {"R0": K.removed, "mean": A.mean_replacement, "R5": A.R5, "R5_static": A.R5_STATIC}
    if net.family != "physarum":
        table = {
            "R0": K.removed,
            "static": A.generic("static", net),
            "mean": A.generic("mean", net),
        }
    out = {}
    for a, init in table.items():
        if arms and a not in arms:
            continue
        p = K.evaluate(net, s, m, u, (0, 10), init, K._identity, aux)
        out[a] = K.scores(p, y)[0].astype(np.float32)
    full = np.ones((1, net.units), np.float32)
    out["intact"] = np.repeat(
        K.scores(K.evaluate(net, s, full, u, (0, 10), aux=aux), y)[0], len(m), 1
    )
    return out


def main():
    res, text = {}, []
    if sys.argv[1] == "confirm":
        seeds, jobs = (
            range(100, 110),
            [("P2_x", "standard"), ("fwp", "standard"), ("hebbian", "standard")],
        )
    else:
        seeds = (0, 1, 2)
        jobs = [("P2_x", ""), ("P2_x", "node"), ("P2_x", "reset")]
        jobs += [
            (m, v) for m in ("fwp", "hebbian", "gru_params", "gru_states") for v in ("", "node")
        ]
    store = {}
    for name, var in jobs:
        rows = [run(name, s, var, 7 if sys.argv[1] == "confirm" else 8) for s in seeds]
        for a in rows[0]:
            x = np.stack([r[a] for r in rows])  # seeds, times, masks, episodes
            store[name, var, a] = x
            res[f"{name}|{var}|{a}"] = (100 * x.mean((2, 3))).tolist()
            print(
                f"{name:11s} {var:9s} {a:10s} t0, t10 = {np.round(100 * x.mean((0, 2, 3)), 1)}",
                flush=True,
            )
    c = lambda n, v, a, t=1: store[n, v, a][:, t]  # noqa: E731
    if sys.argv[1] == "confirm":
        tests = {
            "P2_x R5 - R0": (c("P2_x", "standard", "R5"), c("P2_x", "standard", "R0")),
            "P2_x R5 - mean": (c("P2_x", "standard", "R5"), c("P2_x", "standard", "mean")),
            "P2_x R5 t10 - t0": (c("P2_x", "standard", "R5"), c("P2_x", "standard", "R5", 0)),
            "P2_x R0 t10 - t0": (c("P2_x", "standard", "R0"), c("P2_x", "standard", "R0", 0)),
            "P2_x intact - R5": (c("P2_x", "standard", "intact"), c("P2_x", "standard", "R5")),
            "fwp static - R0": (c("fwp", "standard", "static"), c("fwp", "standard", "R0")),
        }
        for k, (a, b) in tests.items():
            text.append((k, paired(a, b, 1500)))
        # unpaired between families: seeds as the unit
        r = np.array(res["P2_x|standard|R5"])[:, 1]
        for o in ("fwp", "hebbian"):
            q = np.array(res[f"{o}|standard|R0"])[:, 1]
            rng = np.random.default_rng(0)
            bt = [rng.choice(r, 10).mean() - rng.choice(q, 10).mean() for _ in range(5000)]
            text.append(
                (
                    f"P2_x R5 - {o} R0 (unrepaired)",
                    {
                        "diff": r.mean() - q.mean(),
                        "ci": np.percentile(bt, [2.5, 97.5]).tolist(),
                        "by_seed": [r.tolist(), q.tolist()],
                    },
                )
            )
    for k, v in text:
        res[k] = v
        print(
            k,
            round(v["diff"], 2),
            np.round(v["ci"], 2),
            "seeds>0:",
            int(np.sum(np.array(v["by_seed"]) > 0)),
        )
    (K.ART / f"{sys.argv[1]}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
