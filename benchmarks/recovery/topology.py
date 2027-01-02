"""R3: damage at about 20 % of the nodes for each trained topology."""

import json

import arms as A
import core as K
import numpy as np

if __name__ == "__main__":
    out = {}
    for name in ("P2_x", "P2_small_world", "modular"):
        for seed in K.SEEDS:
            net = K.Net(name, seed)
            aux = A.calibration(net)
            u, y = K.episodes("test", 512, seed=21)
            s = K.encode(net, u)
            k = round(0.2 * net.n)
            m = A.masks(net, k, 20, 40)
            row = [
                100
                * K.scores(
                    K.evaluate(net, s, np.ones((1, net.n), np.float32), u, (10,), aux=aux), y
                )[0].mean()
            ]
            row += [
                100 * K.scores(K.evaluate(net, s, m, u, (10,), f, K._identity, aux), y)[0].mean()
                for f in (K.removed, A.R5)
            ]
            rep = np.mean([list(net.report(q).values()) for q in m], 0)
            n = K.N.count_params(net.core)
            out.setdefault(name, []).append([*map(float, row), *rep, n, net.n + len(net.edges)])
        print(
            name,
            "intact, R0, R5, units, states, conn, params, states",
            np.mean(out[name], 0).round(2),
        )
    (K.ART / "topology.json").write_text(json.dumps(out, indent=1))
