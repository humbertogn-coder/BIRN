# ruff: noqa  (exploratory development script, kept as run; see README.md)
from common import *
for s in DEV_SPLITS:
    cells, _ = D.load_split(ROOT / "artifacts/forecast/forecast-v2/cells", s)
    drops = []
    for c in cells:
        q = c["q"]; dq = np.diff(q)
        dq[np.where(D.FIRST_OF_SEG[1:])[0]] = 0  # ignore segment boundaries
        drops.append((dq.min(), c["seed"], c["temps"], c["rates"]))
    drops.sort(key=lambda x: x[0])
    print(s, len(cells), "largest within-segment single-cycle drops (% nominal):")
    for dmin, seed, T, I in drops[:4]:
        print(f"   {100*dmin:7.2f}  cell {seed}  T {np.round(T,0)}  I {np.round(I,2)}")
