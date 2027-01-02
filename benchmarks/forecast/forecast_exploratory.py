"""Post hoc robustness checks of forecast-v1 (docs/FORECAST_RESULTS.md, section 5).

Not pre-registered. Writes artifacts/forecast/forecast-v1/exploratory.json.

python benchmarks/forecast/forecast_exploratory.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = ("test_id", "test_ood")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fmt(c):
    lo, hi = c["ci_diff"]
    return (
        f"{c['mean_a']:.3f} vs {c['mean_b']:.3f} ratio {c['ratio']:.3f} "
        f"CI [{lo:+.4f}, {hi:+.4f}] advantage {c['a_advantage']}"
    )


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("forecast_run_x", "run.py")
    summ = _load("forecast_summary_x", "forecast_summary.py")
    cfg = run.load_cfg(argv[0])
    root = run.out_root(cfg)
    data = run.Data(cfg)
    res, ens = summ.collect(root / "final")
    summ.add_hybrid_ensemble(res, ens, data)
    out = {}

    def ens_rmse(e, d, m, s):
        return run.D.forecast_errors(e[m][s]["q"], d.batches[s]["q_true"])["rmse"]

    # 1. seed-ensemble against seed-ensemble (the registered test compares an ensemble with
    #    an average single model)
    out["ensemble_vs_ensemble"] = {}
    for a, b in (
        ("ens_hybrid", "neural"),
        ("ens_hybrid", "gru"),
        ("ude_mlp", "neural"),
        ("ude_mlp", "gru"),
        ("ude_seq", "neural"),
        ("ude_kan", "neural"),
        ("ude_mlp", "phys"),
    ):
        for s in SPLITS:
            c = summ.compare(ens_rmse(ens, data, a, s), ens_rmse(ens, data, b, s))
            out["ensemble_vs_ensemble"][f"{a}_vs_{b}_{s}"] = c
            print(f"ensemble {a} vs {b} {s}: {_fmt(c)}")

    # 2. single models (per-cell RMSE averaged over seeds)
    out["single_model"] = {}
    for a, b in (
        ("ude_mlp", "neural"),
        ("ude_mlp", "gru"),
        ("ude_seq", "neural"),
        ("ude_kan", "ude_mlp"),
        ("ude_seq", "ude_mlp"),
    ):
        for s in SPLITS:
            c = summ.compare(res[a][s]["rmse"], res[b][s]["rmse"])
            out["single_model"][f"{a}_vs_{b}_{s}"] = c
            print(f"single {a} vs {b} {s}: {_fmt(c)}")

    # 3. OOD cells by type of segment 3 (cold 0-6 C or hot 44-50 C)
    b = data.batches["test_ood"]
    cold = b["temps"][:, 2] < 25
    out["ood_groups"] = {"n_cold": int(cold.sum()), "n_hot": int((~cold).sum())}
    for m in ("ens_hybrid", "ude_mlp", "ude_seq", "neural", "gru", "phys", "gbt"):
        r = res[m]["test_ood"]["rmse"]
        out["ood_groups"][m] = {
            "cold": float(r[cold].mean()),
            "hot": float(r[~cold].mean()),
            "median": float(np.median(r)),
            "max": float(r.max()),
        }
        print(f"ood {m}: cold {r[cold].mean():.3f} hot {r[~cold].mean():.3f}")

    # 4. per-cell wins
    out["wins"] = {}
    for a, c in (("ens_hybrid", "neural"), ("ude_mlp", "neural")):
        for s in SPLITS:
            w = int((res[a][s]["rmse"] < res[c][s]["rmse"]).sum())
            out["wins"][f"{a}_vs_{c}_{s}"] = [w, int(res[a][s]["rmse"].size)]

    # 5. worst OOD cells and the comparison without the worst one
    r = {m: res[m]["test_ood"]["rmse"] for m in ("ens_hybrid", "neural", "phys", "gru")}
    worst = int(np.argmax(r["ens_hybrid"]))
    out["worst_ood_cells"] = [
        {
            "seed": int(b["seeds"][i]),
            "temps": b["temps"][i].tolist(),
            "rates": b["rates"][i].tolist(),
            "rmse": {m: float(v[i]) for m, v in r.items()},
        }
        for i in np.argsort(-r["ens_hybrid"])[:5]
    ]
    keep = np.arange(r["neural"].size) != worst
    out["ood_without_worst"] = {}
    for a, c in (("ens_hybrid", "neural"), ("ude_mlp", "neural"), ("ens_hybrid", "phys")):
        cmp = summ.compare(res[a]["test_ood"]["rmse"][keep], res[c]["test_ood"]["rmse"][keep])
        out["ood_without_worst"][f"{a}_vs_{c}"] = cmp
        print(f"ood without worst {a} vs {c}: {_fmt(cmp)}")

    # 6. data-efficiency runs: single models and seed-ensembles
    out["sizes"] = {}
    for n in (37, 75):
        d_n = run.Data(cfg, n_train=n)
        r_n, e_n = summ.collect(root / "sizes", size=n)
        summ.add_hybrid_ensemble(r_n, e_n, d_n)
        for a, c, kind in (
            ("ude_mlp", "neural", "single"),
            ("ude_seq", "neural", "single"),
            ("ude_kan", "neural", "single"),
            ("ude_mlp", "gru", "single"),
            ("ens_hybrid", "neural", "ensemble"),
            ("ens_hybrid", "gru", "ensemble"),
        ):
            for s in SPLITS:
                if kind == "single":
                    cmp = summ.compare(r_n[a][s]["rmse"], r_n[c][s]["rmse"])
                else:
                    cmp = summ.compare(ens_rmse(e_n, d_n, a, s), ens_rmse(e_n, d_n, c, s))
                out["sizes"][f"n{n}_{kind}_{a}_vs_{c}_{s}"] = cmp
                print(f"n{n} {kind} {a} vs {c} {s}: {_fmt(cmp)}")
        out["sizes"][f"n{n}_ood_table"] = {
            m: float(np.mean(r_n[m]["test_ood"]["rmse"])) for m in r_n
        }

    (root / "exploratory.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
