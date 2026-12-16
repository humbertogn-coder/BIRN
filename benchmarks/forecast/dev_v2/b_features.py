# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""B. Information in early-window features: 2-stage proxy. Oracle latents (full trajectory,
trained ude_mlp globals) regressed on candidate early features; forecast through the model."""
import numpy as np, jax, jax.numpy as jnp, time
from common import *
import optimistix as optx
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV

A = load("a_ude_mlp_s0")
sel = A["config"]
spec = F.Spec(physics=True, correction="mlp", latents=sel["latents"], seed=0)
g = jax.tree_util.tree_map(jnp.asarray, A["params"])
params = (g, None)
d = load_data()
mq, me, mr = F.full_masks(); sd = F.z_prior_sd(spec); sig = sel["sig_eps"]
def residuals(z, args):
    ev, q, eps, rpt = args
    qp, ep, rp = F.observe(F.simulate(spec, g, z, ev))
    parts = [jnp.sqrt(mq) * (qp - q) / F.SIGMA_Q, jnp.sqrt(mr) * (rp - rpt) / F.SIGMA_Q, z / sd]
    if sig is not None:
        parts.insert(1, jnp.sqrt(me) * (ep - eps) / sig)
    return jnp.concatenate(parts)
@jax.jit
def solve(z0, ev, q, eps, rpt):
    return jax.vmap(lambda a, b_, c, d_, e: optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8), a, args=(b_, c, d_, e), max_steps=200, throw=False).value)(z0, ev, q, eps, rpt)
Z = {}
for s in ("train", "dev", "dev_ood"):
    b = d.batches[s]; fb = run._fleet_batch(b)
    z0 = F.infer_latents(spec, params, fb, None, None)
    Z[s] = np.asarray(solve(jnp.asarray(z0), *(jnp.asarray(b[k]) for k in ("events", "q", "eps", "rpt"))))
    Z[s + "_enc"] = z0
save("b_zoracle", Z)

QG = np.linspace(0.1, 4.3, 43)
def vfeat(b):
    v0 = np.array([np.interp(QG, gr[0], v[0]) for gr, v in zip(b["rpt_grid"], b["rpt_v"])])
    v1 = np.array([np.interp(QG, gr[1], v[1]) for gr, v in zip(b["rpt_grid"], b["rpt_v"])])
    return v1 - v0, v0, v1
print("min RPT1 capacity (Ah):", min(float(b["rpt_grid"][:, 1, -1].min()) for b in (d.batches["train"], d.batches["dev"])))
def extra(b):
    q = b["q"][:, D.EARLY_Q]; n = D.EARLY_Q / 50.0
    c2 = np.polyfit(n, q.T, 2)
    e = b["eps"][:, D.EARLY_EPS]
    return np.column_stack([c2[0], c2[1], e[:, :10].mean(1) * 1e3, e[:, 10:30].mean(1) * 1e3, q[:, :5].mean(1)])
def truth(b, s):
    cells, _ = None, None
    return None
feats = {}
dv = {s: vfeat(d.batches[s]) for s in ("train", "dev", "dev_ood")}
pca = PCA(6).fit(dv["train"][0])
print("dV PCA explained", np.round(pca.explained_variance_ratio_, 3))
pca1 = PCA(6).fit(dv["train"][2])
for s in ("train", "dev", "dev_ood"):
    b = d.batches[s]
    base = b["enc_raw"]
    feats.setdefault("F0 v1 features", {})[s] = base
    feats.setdefault("F0 + dV PCA6", {})[s] = np.column_stack([base, pca.transform(dv[s][0])])
    feats.setdefault("F0 + V1 PCA6", {})[s] = np.column_stack([base, pca1.transform(dv[s][2])])
    feats.setdefault("F0 + extra", {})[s] = np.column_stack([base, extra(b)])
    feats.setdefault("F0 + dV + extra", {})[s] = np.column_stack([base, pca.transform(dv[s][0]), extra(b)])
    feats.setdefault("F0 + full dV (43)", {})[s] = np.column_stack([base, dv[s][0]])
# ceiling: true multipliers
import json
def true_params(s):
    seeds = d.batches[s]["seeds"]
    out = []
    for split in ("train", "val", "test_id", "test_ood"):
        pass
    return None
cells_all = {}
for split in ("train", "val", "test_id", "test_ood"):
    for c in D.load_split(ROOT / "artifacts/forecast/forecast-v2/cells", split)[0]:
        cells_all[c["seed"]] = c["params"]
keys = sorted(next(iter(cells_all.values())).keys())
print("param keys", keys)
for s in ("train", "dev", "dev_ood"):
    P = np.log(np.array([[cells_all[int(sd_)][k] for k in keys] for sd_ in d.batches[s]["seeds"]]))
    feats.setdefault("TRUE multipliers + T1,I1", {})[s] = np.column_stack([P, d.batches[s]["enc_raw"][:, -2:]])
    feats.setdefault("TRUE + F0", {})[s] = np.column_stack([P, d.batches[s]["enc_raw"]])

def evaluate(name, X):
    out = {}
    for model_name, mk in (("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))),
                           ("kernel", lambda: GridSearchCV(make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")), {"kernelridge__alpha": [1e-3, 1e-2, 1e-1, 1], "kernelridge__gamma": [0.01, 0.03, 0.1, 0.3]}, cv=5))):
        m = mk().fit(X["train"], Z["train"])
        r = []
        for s in ("dev", "dev_ood"):
            zp = m.predict(X[s])
            q, _ = F.predict(spec, params, zp, run._fleet_batch(d.batches[s]))
            r.append(rmse(q, d.batches[s]).mean())
        out[model_name] = r
    print(f"{name:28s} ridge dev {out['ridge'][0]:.3f} ood {out['ridge'][1]:.3f} | kernel dev {out['kernel'][0]:.3f} ood {out['kernel'][1]:.3f}", flush=True)
for s in ("dev", "dev_ood"):
    q, _ = F.predict(spec, params, Z[s + "_enc"], run._fleet_batch(d.batches[s]))
    qo, _ = F.predict(spec, params, Z[s], run._fleet_batch(d.batches[s]))
    print(f"end-to-end encoder {s}: {rmse(q, d.batches[s]).mean():.3f}; oracle {rmse(qo, d.batches[s]).mean():.3f}")
for name, X in feats.items():
    evaluate(name, X)
