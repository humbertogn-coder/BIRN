"""Registered analysis of physarum-v1 (docs/PHYSARUM_PROTOCOL.md, section 6) and post hoc checks."""

from __future__ import annotations

import json

import common as C
import numpy as np

CFG = json.loads((C.ROOT / "configs/physarum/physarum_v1.json").read_text())
SEEDS = CFG["seeds"]


def load(directory="final"):
    out = {}
    for p in sorted((C.ART / directory).glob("*.npz")):
        t, m, s = p.stem.split("__")
        z = np.load(p)
        out[t, m, int(s[1:])] = {k: z[k] for k in z.files} | {"meta": json.loads(str(z["meta"]))}
    return out


def assoc_err(r, delays, key="pred"):
    """Per-episode squared error, averaged over queries, concatenated over delays."""
    return np.concatenate([((r[f"{key}_{d}"] - r[f"y_{d}"]) ** 2).mean(1) for d in delays])


def switch_err(r, key="pred"):
    return ((r[key] - r["y"]) ** 2).mean(1)


def stack(runs, task, m, f):
    return np.stack([f(runs[task, m, s]) for s in SEEDS])


def compare(a, b, root=False, n=5000):
    """a, b: (seed, episode) errors. Lower-is-better comparison of a against b."""
    g = np.sqrt if root else (lambda x: x)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.shape[1], (n, a.shape[1]))
    stat = lambda x, i: g(x[:, i].mean(-1)).mean(0)  # noqa: E731
    boot = np.array([stat(a, i) - stat(b, i) for i in idx])
    ma, mb = g(a.mean(1)), g(b.mean(1))
    ci = np.percentile(boot, [2.5, 97.5])
    lower = 1 - ma.mean() / mb.mean()
    better = bool(lower >= 0.15 and ci[1] < 0 and np.all(ma < mb))
    return {
        "a": float(ma.mean()),
        "b": float(mb.mean()),
        "a_seeds": ma.tolist(),
        "b_seeds": mb.tolist(),
        "lower_by": float(lower),
        "ci": ci.tolist(),
        "better": better,
    }


def retained(r, d):
    e = {
        k: assoc_err(r, [d], k).mean() for k in ("pred", "reset_nodes", "reset_edges", "reset_both")
    }
    span = e["reset_both"] - e["pred"]
    return e, {k: float((e["reset_both"] - e[k]) / span) for k in ("reset_nodes", "reset_edges")}


def main():
    runs = load()
    out = {"table": {}, "retention": {}}
    for t, m, _s in runs:
        if m in out["table"].setdefault(t, {}):
            continue
        rs = [runs[t, m, s] for s in SEEDS]
        meta = [r["meta"] for r in rs]
        row = {
            "params": meta[0]["params"],
            "states": meta[0]["node_states"] + meta[0]["edge_states"],
            "val": [x["val"] for x in meta],
            "train_s": float(np.mean([x["train_s"] for x in meta])),
            "compile_s": float(np.mean([x["compile_s"] for x in meta])),
            "infer_us": float(np.mean([r["infer_us_per_step"] for r in rs])),
        }
        if t == "assoc":
            for d in CFG["test_delays"]:
                row[f"mse_{d}"] = [float(assoc_err(r, [d]).mean()) for r in rs]
                row[f"acc_{d}"] = [
                    float(((r[f"pred_{d}"] > 0) == (r[f"y_{d}"] > 0)).mean()) for r in rs
                ]
            if "frozen_pred" in rs[0]:
                row["mse_frozen"] = [
                    float(((r["frozen_pred"] - r["frozen_y"]) ** 2).mean()) for r in rs
                ]
            for d in CFG["reset_delays"]:
                out["retention"][f"{m}_{d}"] = [
                    {"mse": {k: float(v) for k, v in e.items()}, "retained": q}
                    for e, q in (retained(r, d) for r in rs)
                ]
        else:
            var = rs[0]["y"].var()
            row["nrmse"] = [float(np.sqrt(switch_err(r).mean() / var)) for r in rs]
            if "frozen_pred" in rs[0]:
                row["nrmse_frozen"] = [
                    float(np.sqrt(switch_err(r, "frozen_pred").mean() / var)) for r in rs
                ]
            late = (rs[0]["regime"] > 0) & (rs[0]["since"] < 15)
            row["by_since"] = [
                float(
                    np.mean(
                        [
                            np.sqrt(
                                ((r["pred"] - r["y"])[late & (r["since"] == k)] ** 2).mean() / var
                            )
                            for r in rs
                        ]
                    )
                )
                for k in range(15)
            ]
        out["table"][t][m] = row
    a5 = lambda m: stack(runs, "assoc", m, lambda r: assoc_err(r, [5, 20]))  # noqa: E731
    sw = lambda m: stack(runs, "switch", m, switch_err)  # noqa: E731
    pa, ps = CFG["primary"]["assoc"], CFG["primary"]["switch"]
    ba = min(CFG["matched_controls"], key=lambda m: a5(m).mean())
    bs = min(CFG["matched_controls"], key=lambda m: np.sqrt(sw(m).mean(1)).mean())
    out["best_matched"] = {"assoc": ba, "switch": bs}
    out["M_assoc"], out["M_switch"] = compare(a5(pa), a5(ba)), compare(sw(ps), sw(bs), True)
    out["vs_P0_assoc"] = compare(a5(pa), a5("P0_fixed"))
    out["vs_P0_switch"] = compare(sw(ps), sw("P0_fixed"), True)
    out["H3"] = {
        d: compare(
            *(
                stack(runs, "assoc", m, lambda r, d=d: assoc_err(r, [d]))
                for m in (pa, "P0_extra_states")
            )
        )
        for d in (50, 100)
    }
    ret = [r["retained"] for r in out["retention"][f"{pa}_20"]]
    tab = out["table"]
    out["outcomes"] = {
        "M": out["M_assoc"]["better"] or out["M_switch"]["better"],
        "H1": bool(
            np.mean([r["reset_nodes"] for r in ret]) >= 0.8
            and np.mean([r["reset_edges"] for r in ret]) <= 0.2
        ),
        "H2": bool(
            out["vs_P0_assoc"]["better"]
            and out["vs_P0_assoc"]["a"] < 0.5
            and np.mean(tab["assoc"][pa]["mse_frozen"]) > 0.75
        ),
        "H3": all(v["better"] and v["a"] < 0.75 for v in out["H3"].values()),
        "H7": any(
            tab[t][p]["infer_us"] <= tab[t][b]["infer_us"] and c["a"] <= 1.05 * c["b"]
            for t, p, b, c in (
                ("assoc", pa, ba, out["M_assoc"]),
                ("switch", ps, bs, out["M_switch"]),
            )
        ),
    }
    (C.ART / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["outcomes"]), out["best_matched"])
    for k in ("M_assoc", "M_switch", "vs_P0_assoc", "vs_P0_switch"):
        c = out[k]
        print(k, {q: v if q == "better" else np.round(v, 3).tolist() for q, v in c.items()})
    print(
        "H3", {d: (round(v["a"], 3), round(v["b"], 3), v["better"]) for d, v in out["H3"].items()}
    )
    for t in tab:
        for m, r in tab[t].items():
            keys = [k for k in r if k.startswith(("mse", "acc_5", "acc_20", "nrmse"))]
            print(
                f"{t} {m:16s} p{r['params']:5d} s{r['states']:3d} {r['infer_us']:.2f}us",
                f"tr{r['train_s']:.0f}s",
                {k: [round(x, 3) for x in r[k]] for k in keys},
            )
    print(
        "switch by_since",
        {m: np.round(r["by_since"], 2).tolist() for m, r in tab["switch"].items()},
    )
    for k, v in out["retention"].items():
        if k.endswith("_20") and not k.startswith("gru"):
            print("retained", k, [{a: round(b, 2) for a, b in x["retained"].items()} for x in v])
    print("cpu min", sum(r["meta"]["cpu_s"] for r in runs.values()) / 60)


if __name__ == "__main__":
    main()
