"""Stage 1: reproduce the reported lesion table with the frozen Physarum Hill checkpoints."""

import json

import arms as A
import core as K
import numpy as np

REPORTED = {
    0: (93.35, None),
    1: (80.31, 91.13),
    2: (70.61, 88.31),
    3: (64.04, 84.38),
    5: (57.03, 74.21),
}

if __name__ == "__main__":
    out = {}
    for seed in K.SEEDS:
        net = K.Net("P2_x", seed)
        aux = A.calibration(net)
        u, y = K.episodes("val", 1024, seed=1)  # the test keys stay untouched before the freeze
        s = K.encode(net, u)
        for k in REPORTED:
            m = A.masks(net, k, 60, 1)
            r = [float(A.summarize(K.evaluate(net, s, m, u, aux=aux), y)[0][0])]
            r.append(
                float(
                    A.summarize(K.evaluate(net, s, m, u, init=A.mean_replacement, aux=aux), y)[0][0]
                )
            )
            out.setdefault(k, []).append(r)
    for k, v in out.items():
        print(
            k,
            "removed / mean-replaced",
            np.mean(v, 0).round(2),
            "reported",
            REPORTED[k],
            np.round(v, 1).tolist(),
        )
    (K.ART / "stage1.json").write_text(json.dumps(out, indent=1))
