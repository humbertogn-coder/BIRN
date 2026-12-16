# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""D. Ensembles of v1 final predictions on the development cells (val + test_id; test_ood)."""
import itertools, numpy as np, glob
from common import *
root = ROOT / "artifacts/forecast/forecast-v1/final"
d = load_data()
preds = {}
for p in sorted(root.glob("*.npz")):
    m = p.name.split("__")[0]; z = np.load(p)
    preds.setdefault(m, []).append({s: z[f"{s}_q"] for s in ("val", "test_id", "test_ood")})
ens = {m: {s: np.mean([r[s] for r in v], 0) for s in ("val", "test_id", "test_ood")} for m, v in preds.items()}
def score(q, s): return rmse(q, d.batches[s]).mean()
print("seed-ensembles: val / test_id / test_ood")
for m in sorted(ens, key=lambda m: score(ens[m]["val"], "val")):
    print(f"  {m:10s} {score(ens[m]['val'],'val'):.3f} {score(ens[m]['test_id'],'test_id'):.3f} {score(ens[m]['test_ood'],'test_ood'):.3f}")
good = ["ude_mlp", "ude_seq", "ude_kan", "neural", "gru"]
rows = []
for k in (2, 3, 4, 5):
    for combo in itertools.combinations(good, k):
        q = {s: np.mean([ens[m][s] for m in combo], 0) for s in ("val", "test_id", "test_ood")}
        rows.append((score(q["val"], "val"), score(q["test_id"], "test_id"), score(q["test_ood"], "test_ood"), combo))
rows.sort()
print("equal-weight combos of seed-ensembles, best by val:")
for r in rows[:8]:
    print(f"  val {r[0]:.3f} test_id {r[1]:.3f} ood {r[2]:.3f}  {'+'.join(r[3])}")
