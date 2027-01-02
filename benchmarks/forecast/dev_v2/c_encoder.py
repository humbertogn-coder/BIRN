# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""C. End-to-end ude_mlp (frozen v1 config otherwise) with different encoder features."""
import sys, time, numpy as np
from common import *
import features as FT
kind, seed = sys.argv[1], int(sys.argv[2])
name = sys.argv[3] if len(sys.argv) > 3 else "ude_mlp"
over = sys.argv[4] if len(sys.argv) > 4 else ""
sel = dict(run.load_cfg(ROOT / "configs/forecast/forecast_v1_selection.json")["selected"][name])
for kv in filter(None, over.split(",")):
    k, v = kv.split("="); sel[k] = None if v == "None" else (v if k == "latents" else float(v))
tag = over.replace("=", "").replace(",", "_")
d = load_data()
tp = None
if "true" in kind:
    P = {}
    for split in ("train", "val", "test_id", "test_ood"):
        for c in D.load_split(ROOT / "artifacts/forecast/forecast-v2/cells", split)[0]:
            P[c["seed"]] = c["params"]
    keys = sorted(next(iter(P.values())))
    tp = {s: np.log(np.array([[P[int(x)][k] for k in keys] for x in b["seeds"]])) for s, b in d.batches.items()}
FT.build(d, kind, tp)
t0 = time.time()
spec, params, hist = run.fit_fleet_model(name, sel, seed, d)
out = {}
for s in ("dev", "dev_ood"):
    q, r, z = F.forecast(spec, params, run._fleet_batch(d.batches[s]), sig_eps=sel["sig_eps"])
    out[s] = q
    print(f"{name} {kind} {tag} s{seed} {s}: {rmse(q, d.batches[s]).mean():.3f}", flush=True)
print("seconds", round(time.time() - t0))
save(f"c_{name}_{kind}_{tag}_s{seed}", out)
