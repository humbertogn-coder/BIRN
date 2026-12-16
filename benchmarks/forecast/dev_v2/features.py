# ruff: noqa  (exploratory development script, kept as run; see README.md)
"""Candidate early-window encoder features for forecast-v2 development."""
import numpy as np
from sklearn.decomposition import PCA
from birn.forecast import data as D

QG = np.linspace(0.1, 4.3, 43)

def dv_curves(b):
    v0 = np.array([np.interp(QG, gr[0], v[0]) for gr, v in zip(b["rpt_grid"], b["rpt_v"])])
    v1 = np.array([np.interp(QG, gr[1], v[1]) for gr, v in zip(b["rpt_grid"], b["rpt_v"])])
    return v1 - v0, v1

def extra(b):
    q = b["q"][:, D.EARLY_Q]; n = D.EARLY_Q / 50.0
    c2 = np.polyfit(n, q.T, 2)
    e = b["eps"][:, D.EARLY_EPS]
    return np.column_stack([c2[0], c2[1], e[:, :10].mean(1) * 1e3, e[:, 10:30].mean(1) * 1e3, q[:, :5].mean(1)])

def build(data, kind, true_params=None):
    """Replace batches[s]['enc'] by standardized features of ``kind`` (fitted on train)."""
    bs = data.batches
    raw = {s: b["enc_raw"] for s, b in bs.items()}
    if "dv" in kind or "v1pca" in kind:
        cur = {s: dv_curves(b) for s, b in bs.items()}
        k = int(kind.split("pca")[1].split("_")[0]) if "pca" in kind else 6
        idx = 0 if "dv" in kind else 1
        pca = PCA(k).fit(cur["train"][idx])
        raw = {s: np.column_stack([raw[s], pca.transform(cur[s][idx])]) for s in bs}
    if "extra" in kind:
        raw = {s: np.column_stack([raw[s], extra(bs[s])]) for s in bs}
    if "proto" in kind:  # the known future protocol (segments 2-5)
        raw = {s: np.column_stack([raw[s], (bs[s]["temps"][:, 1:] - 25.0) / 15.0, bs[s]["rates"][:, 1:]]) for s in bs}
    if "true" in kind:
        raw = {s: np.column_stack([raw[s], true_params[s]]) for s in bs}
    mu, sd = raw["train"].mean(0), raw["train"].std(0) + 1e-9
    for s in bs:
        bs[s]["enc"] = (raw[s] - mu) / sd
    return data
