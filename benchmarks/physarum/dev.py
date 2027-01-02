"""Development runs (seed 900, development data only): learning rate and topology.

python benchmarks/physarum/dev.py {lr,topology}
"""

from __future__ import annotations

import json
import sys
import time

import common as C

if __name__ == "__main__":
    out = C.ART / f"dev_{sys.argv[1]}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    if sys.argv[1] == "lr":
        jobs = [(m, lr) for m in C.TUNED if m != "P2_small_world" for lr in C.LRS]
        # grid extended for the contenders whose best rate was the upper edge
        jobs += [("P2_small_world", lr) for lr in (3e-2, 1e-1)]
        edge = ("P2_x", "P2_xD", "P2_linear", "gru_params", "gru_states", "hebbian")
        jobs += [(m, 1e-1) for m in (*edge, "fast_weights", "fwp")]
    else:
        jobs = [(m, 1e-2) for m in C.TOPOLOGIES]
    t0 = time.process_time()
    for task in C.TASKS:
        for m, lr in jobs:
            key = f"{task}|{m}|{lr}"
            if key in res:
                continue
            _, info = C.train(task, m, seed=900, lr=lr, steps=C.DEV_STEPS)
            res[key] = {k: info[k] for k in ("val", "train_s", "compile_s", "finite")}
            print(f"{key:42s} val {info['val']:.4f} ({info['train_s']:.0f} s)", flush=True)
            out.write_text(json.dumps(res, indent=1))
    print("cpu_s", time.process_time() - t0)
