"""Compute and freeze the criticism-v1 designs (JAX environment).

python benchmarks/criticism/designs.py CONFIG
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from birn.criticism import design as dz
from birn.criticism import reduced as rd

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    dcfg = cfg["design"]
    thetas = dz.prior_draws(dcfg["prior_draws"], dcfg["prior_seed"])
    seqs = dz.all_sequences()
    t0 = time.time()
    info = dz.cell_information(thetas, seqs)
    seconds = time.time() - t0
    n = cfg["max_cells"]
    out = {
        "prior_draws": dcfg["prior_draws"],
        "prior_seed": dcfg["prior_seed"],
        "information_seconds": round(seconds, 1),
        "levels": rd.LEVELS,
        "strategies": {},
        "criteria": {},
    }
    for name, kind in (("d_optimal", "d"), ("criticism", "c")):
        chosen, values = dz.greedy(info, kind, n)
        out["strategies"][name] = {"sequences": seqs[chosen].tolist(), "criterion": values}
    conv_idx = [int(np.flatnonzero((seqs == k).all(axis=1))[0]) for k in cfg["conventional_matrix"]]
    out["strategies"]["conventional"] = {"sequences": seqs[conv_idx].tolist()}
    for name, entry in out["strategies"].items():
        idx = [
            int(np.flatnonzero((seqs == np.array(s)).all(axis=1))[0]) for s in entry["sequences"]
        ]
        out["criteria"][name] = {
            str(b): {k: dz.design_value(info[:, idx[:b]], k) for k in ("d", "c")}
            for b in cfg["budgets"]
        }
    rng = np.random.default_rng(12345)
    rand = {str(b): {"d": [], "c": []} for b in cfg["budgets"]}
    for _ in range(100):
        idx = rng.integers(0, len(seqs), n)
        for b in cfg["budgets"]:
            for k in ("d", "c"):
                rand[str(b)][k].append(dz.design_value(info[:, idx[:b]], k))
    out["criteria"]["random_100_draws"] = {
        b: {k: float(np.mean(v)) for k, v in c.items()} for b, c in rand.items()
    }
    path = ROOT / "configs" / "criticism" / f"{cfg['experiment'].replace('-', '_')}_designs.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "levels"}, indent=1))


if __name__ == "__main__":
    main()
