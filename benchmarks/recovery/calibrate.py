"""Validation-only tuning of R1, R2 and R5 (training keys, 20 % removal, 10 recovery steps)."""

import json

import arms as A
import core as K
import numpy as np

T = (0, 1, 5, 10, 20)
if __name__ == "__main__":
    grid = {"R0": (K.removed, K._identity, {}), "uniform": (A.uniform, K._identity, {})}
    for g in (0.01, 0.03, 0.1, 0.3, 1.0):
        grid[f"R1 g={g}"] = (K.removed, A.r1, {"gamma": g})
    for nm, rule in (("fixed", A.r2_fixed), ("adaptive", A.r2_adaptive)):
        for rho in (0.003, 0.01, 0.03, 0.1):
            for p in (0.5, 1.0, 2.0):
                grid[f"R2 {nm} rho={rho} p={p}"] = (K.removed, rule, {"rho": rho, "p": p})
    for (x, d), f in A.REPLACE.items():
        if x == "equilibrium" or d == "static":
            grid[f"R5 x={x} D={d}"] = (f, K._identity, {})
    grid["mean replacement"] = (A.mean_replacement, K._identity, {})
    res = {}
    for seed in K.SEEDS:
        net = K.Net("P2_x", seed)
        aux = A.calibration(net) | {"gamma": 0.0, "rho": 0.0, "p": 1.0}
        u, y = K.episodes("val", 384, seed=2)
        s = K.encode(net, u)
        m, full = A.masks(net, 2, 20, 2), np.ones((1, 10), np.float32)
        for name, (init, rule, kw) in grid.items():
            a = A.summarize(K.evaluate(net, s, m, u, T, init, rule, aux | kw), y)[0]
            i = A.summarize(K.evaluate(net, s, full, u, (0, 10), init, rule, aux | kw), y)[0]
            res.setdefault(name, []).append([*a.tolist(), *i.tolist()])
    print("accuracy at recovery", T, "| intact at 0, 10")
    for k, v in res.items():
        print(f"{k:32s}", np.mean(v, 0).round(1), "t10 by seed", np.round(np.array(v)[:, 3], 1))
    (K.ART / "calibration.json").write_text(json.dumps(res, indent=1))
