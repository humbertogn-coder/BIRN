"""Hierarchical bootstrap over training seeds, damage masks and episodes."""

import numpy as np


def paired(a, b, n=4000, seed=0):
    """a, b: (seeds, masks, episodes) paired accuracies in [0, 1]. Difference in points."""
    d = 100 * (np.asarray(a, np.float64) - np.asarray(b, np.float64))
    rng = np.random.default_rng(seed)
    ns, nm, ne = d.shape
    out = np.empty(n)
    for i in range(n):
        s = rng.integers(0, ns, ns)
        out[i] = np.mean(
            [d[q][rng.integers(0, nm, nm)].mean(0)[rng.integers(0, ne, ne)].mean() for q in s]
        )
    return {
        "diff": float(d.mean()),
        "ci": np.percentile(out, [2.5, 97.5]).tolist(),
        "by_seed": d.mean((1, 2)).tolist(),
    }
