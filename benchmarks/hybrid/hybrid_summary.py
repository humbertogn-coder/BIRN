"""Pre-registered analysis of hybrid-v1 (rules in docs/HYBRID_PROTOCOL.md).

python benchmarks/hybrid/hybrid_summary.py CONFIG
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GAIN = 0.90  # "better": geometric-mean NMSE ratio <= 0.90 ...
SEED_WINS = 4  # ... and better in >= 4 of 5 paired seeds (symmetric for "worse")
NONINF = 1.10  # non-inferiority margin for H2
FULL, LOW, NOISY = 5, (0, 1, 2), 6  # slot indices
ACT_COST = ("chem2", "chem_order", "chem_inhib", "chem_auto", "chem_comp", "chem_mix")
ABLATIONS = [
    ("chem2", "softsign"),
    ("chem2", "rational"),
    ("chem2", "chem2_softplus"),
    ("chem2", "chem2_split"),
    ("chem_mix", "mix_conv"),
    ("chem_order", "chem2"),
    ("int_kinetic", "int_product"),
    ("int_kinetic", "int_softmin"),
    ("int_kinetic", "int_both"),
    ("int_equilibrium", "int_softmin"),
    ("int_catalytic", "int_product"),
    ("int_kinetic", "mult"),
    ("res_chem", "res_conv"),
    ("res_int", "res_conv"),
    ("chem_first", "gelu"),
]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Table:
    def __init__(self, rows, seeds):
        self.rows = {(r["model"], r["problem"], r["budget"]): r for r in rows if "failed" not in r}
        self.seeds = seeds

    def get(self, model, problem, budget="M", slot=FULL, split="test_id"):
        r = self.rows.get((model, problem, budget))
        if r is None:
            return None
        vals = {(x["seed"], x["slot"]): v for x, v in zip(r["runs"], r[split], strict=True)}
        out = np.array([vals[(s, slot)] for s in self.seeds], dtype=float)
        return np.where(np.isfinite(out), out, 1e3)


def gmean(x):
    return float(np.exp(np.mean(np.log(np.maximum(x, 1e-12)))))


def compare(a, b):
    """Chemical ``a`` vs baseline ``b`` (per-seed NMSE arrays)."""
    ratio = gmean(a) / gmean(b)
    better, worse = int(np.sum(a < b)), int(np.sum(a > b))
    return {
        "ratio": ratio,
        "seeds_better": better,
        "win": bool(ratio <= GAIN and better >= SEED_WINS),
        "loss": bool(ratio >= 1 / GAIN and worse >= SEED_WINS),
    }


def paired_rule(cells, min_wins, min_nonfav, problems):
    wins = [c for c in cells if c["win"]]
    losses = [c for c in cells if c["loss"]]
    nonfav = [c for c in wins if not problems[c["problem"]].favourable]
    ok = len(wins) >= min_wins and len(nonfav) >= min_nonfav and len(wins) > len(losses)
    return {
        "cells": cells,
        "wins": len(wins),
        "losses": len(losses),
        "wins_nonfavourable": len(nonfav),
        "supported": bool(ok),
    }


def chosen_cells(tab, sel, problems, chem_set, base_set, slots, split, budget="M", groups=(1, 2)):
    cells = []
    for p, prob in problems.items():
        if prob.group not in groups:
            continue
        cm, bm = sel["chosen"][p][chem_set], sel["chosen"][p][base_set]
        for s in slots:
            a, b = tab.get(cm, p, budget, s, split), tab.get(bm, p, budget, s, split)
            cells.append({"problem": p, "slot": s, "chem": cm, "base": bm, **compare(a, b)})
    return cells


def h2(tab, sel, problems):
    cells, n_chem, n_base = [], 0, 0
    for p in problems:
        cm, bm = sel["chosen"][p]["chem_all"], sel["chosen"][p]["base_all"]
        ref = gmean(tab.get(bm, p, "M"))
        chem_s, base_s = tab.get(cm, p, "S"), tab.get(bm, p, "S")
        rc, rb = gmean(chem_s) / ref, gmean(base_s) / ref
        n_chem += rc <= NONINF
        n_base += rb <= NONINF
        cells.append(
            {
                "problem": p,
                "chem": cm,
                "base": bm,
                "chem_S_over_base_M": rc,
                "base_S_over_base_M": rb,
                "params": {
                    "chem_S": tab.rows[(cm, p, "S")]["n_params"],
                    "base_S": tab.rows[(bm, p, "S")]["n_params"],
                    "base_M": tab.rows[(bm, p, "M")]["n_params"],
                },
            }
        )
    return {
        "cells": cells,
        "chem_noninferior": int(n_chem),
        "base_noninferior": int(n_base),
        "supported": bool(n_chem >= n_base + 3),
    }


def h6(cost):
    if cost is None:
        return {"supported": None, "note": "cost.json missing"}
    g, prod = cost["gelu"], cost["int_product"]
    rows, ok_acts = {}, 0
    for m in ACT_COST:
        t = cost[m]["train_step_us"] / g["train_step_us"]
        i = cost[m]["inference_ms"] / g["inference_ms"]
        rows[m] = {"train_ratio": t, "inference_ratio": i, "ok": bool(t <= 1.25 and i <= 1.25)}
        ok_acts += rows[m]["ok"]
    t = cost["int_kinetic"]["train_step_us"] / prod["train_step_us"]
    i = cost["int_kinetic"]["inference_ms"] / prod["inference_ms"]
    rows["int_kinetic_vs_product"] = {
        "train_ratio": t,
        "inference_ratio": i,
        "ok": bool(t <= 1.5 and i <= 1.5),
    }
    return {
        "rows": rows,
        "activations_ok": ok_acts,
        "supported": bool(ok_acts >= 4 and rows["int_kinetic_vs_product"]["ok"]),
    }


def mixture_specialisation(tab, problems, model, kinds):
    per, distinct = {}, Counter()
    for p in problems:
        r = tab.rows.get((model, p, "M"))
        w = np.array(r["aux"]["mix_weights"])  # (runs, 2 layers, K)
        idx = [i for i, x in enumerate(r["runs"]) if x["slot"] == FULL]
        mean_w = w[idx].mean(axis=1)  # (seeds, K)
        dom = mean_w.argmax(axis=1)
        top, count = Counter(dom.tolist()).most_common(1)[0]
        consistent = count >= SEED_WINS
        weight = float(mean_w[:, top].mean())
        per[p] = {
            "dominant": kinds[top],
            "seeds": int(count),
            "weight": weight,
            "consistent": bool(consistent and weight >= 0.4),
            "mean_weights": mean_w.mean(0).tolist(),
        }
        if per[p]["consistent"]:
            distinct[kinds[top]] += 1
    n_cons = sum(v["consistent"] for v in per.values())
    return {
        "per_problem": per,
        "consistent": n_cons,
        "distinct_dominant": len(distinct),
        "supported": bool(n_cons >= 8 and len(distinct) >= 3),
    }


def residual(tab, problems):
    cells = []
    for p in problems:
        a, b = tab.get("res_chem", p), tab.get("res_conv", p)
        r = tab.rows[("res_chem", p, "M")]
        idx = [i for i, x in enumerate(r["runs"]) if x["slot"] == FULL]
        lam = np.abs(np.array(r["aux"]["lam"])[idx])
        contr = np.array(r["aux"]["contribution_ratio"])[idx]
        rc = tab.rows[("res_conv", p, "M")]
        contr_conv = np.array(rc["aux"]["contribution_ratio"])[idx]
        cells.append(
            {
                "problem": p,
                **compare(a, b),
                "abs_lambda_median": float(np.median(lam)),
                "contribution_median": float(np.median(contr)),
                "contribution_conv_median": float(np.median(contr_conv)),
            }
        )
    wins = sum(c["win"] for c in cells)
    losses = sum(c["loss"] for c in cells)
    used = float(np.median([c["contribution_median"] for c in cells]))
    return {
        "cells": cells,
        "wins": wins,
        "losses": losses,
        "advantage": bool(wins >= 4 and wins > losses),
        "median_contribution": used,
        "branch_used": bool(used >= 0.1),
    }


def ablations(tab, problems):
    out = {}
    for a, b in ABLATIONS:
        cells = [{"problem": p, **compare(tab.get(a, p), tab.get(b, p))} for p in problems]
        out[f"{a}_vs_{b}"] = {
            "wins": sum(c["win"] for c in cells),
            "losses": sum(c["loss"] for c in cells),
            "median_ratio": float(np.median([c["ratio"] for c in cells])),
            "cells": cells,
        }
    return out


def stability(tab, models):
    out = {}
    for m in models:
        rows = [r for (mm, _, b), r in tab.rows.items() if mm == m and b == "M"]
        out[m] = {
            "runs_with_nonfinite_grad": int(
                sum(np.sum(np.array(r["grad_nonfinite"]) > 0) for r in rows)
            ),
            "mean_fraction_clipped": float(np.mean([np.mean(r["grad_clipped"]) for r in rows])),
            "median_best_step": float(np.median(np.concatenate([r["best_step"] for r in rows]))),
            "nonfinite_test": int(
                sum(np.sum(~np.isfinite(np.array(r["test_id"], dtype=float))) for r in rows)
            ),
        }
    return out


def summarise(cfg, rows, sel, cost, problems, models):
    tab = Table(rows, cfg["evaluation"]["seeds"])
    group2 = {p: v for p, v in problems.items() if v.group == 2}
    out = {
        "rows": len(rows),
        "failed": sum("failed" in r for r in rows),
        "H1": paired_rule(
            chosen_cells(tab, sel, problems, "chem_A", "base_A", [FULL], "test_id"), 4, 2, problems
        ),
        "H2": h2(tab, sel, problems),
        "H3": paired_rule(
            chosen_cells(tab, sel, group2, "chem_A", "base_A", LOW, "test_id"), 7, 2, problems
        ),
        "H4": paired_rule(
            chosen_cells(tab, sel, problems, "chem_A", "base_A", [FULL], "test_ood"), 4, 2, problems
        ),
        "H5": paired_rule(
            chosen_cells(tab, sel, problems, "chem_B", "base_B", [FULL], "test_id"), 4, 0, problems
        ),
        "H6": h6(cost),
        "H7": mixture_specialisation(
            tab,
            problems,
            "chem_mix",
            ("second_order", "inhibition", "autocatalytic", "competitive"),
        ),
        "H7_conventional_mixture": mixture_specialisation(
            tab, problems, "mix_conv", ("tanh", "gelu", "silu", "softplus")
        ),
        "residual": residual(tab, problems),
        "noise_high": paired_rule(
            chosen_cells(tab, sel, problems, "chem_A", "base_A", [NOISY], "test_id"), 4, 2, problems
        ),
        "overall_chem_all_vs_base_all": paired_rule(
            chosen_cells(tab, sel, problems, "chem_all", "base_all", [FULL], "test_id"),
            4,
            2,
            problems,
        ),
        "ablations": ablations(tab, problems),
        "stability": stability(tab, models),
    }
    accuracy = any(out[h]["supported"] for h in ("H1", "H3", "H4", "H5"))
    out["decision"] = {
        "real_data": bool(accuracy or out["residual"]["advantage"]),
        "recurrent_and_temporal": bool(out["H1"]["supported"] or out["H5"]["supported"]),
        "stop_complex_architectures": not bool(accuracy or out["residual"]["advantage"]),
    }
    # descriptive per-problem table of geometric-mean NMSE, budget M, full data
    out["nmse_gmean"] = {
        p: {m: gmean(tab.get(m, p)) for m in models if tab.get(m, p) is not None} for p in problems
    }
    out["nmse_gmean_ood"] = {
        p: {m: gmean(tab.get(m, p, split="test_ood")) for m in models if tab.get(m, p) is not None}
        for p in problems
    }
    out["nmse_gmean_by_slot"] = {
        p: {
            m: [gmean(tab.get(m, p, slot=s)) for s in range(7)]
            for m in models
            if tab.get(m, p) is not None
        }
        for p in problems
    }
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = _load("hybrid_run_s", "run.py")
    cfg = run.load(argv[0])
    sel = run.load(run.selection_path(cfg))
    directory = run.out_dir(cfg)
    rows = run.read_rows(directory, "evaluation")
    cost_path = directory / "cost.json"
    cost = json.loads(cost_path.read_text()) if cost_path.exists() else None
    out = summarise(cfg, rows, sel, cost, run.P.PROBLEMS, run.M.ALL_MODELS)
    (directory / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7"):
        r = out[h]
        extra = {
            k: r[k]
            for k in (
                "wins",
                "losses",
                "wins_nonfavourable",
                "chem_noninferior",
                "base_noninferior",
                "activations_ok",
                "consistent",
                "distinct_dominant",
            )
            if k in r
        }
        print(h, "supported" if r["supported"] else "not supported", extra)
    print(
        "residual",
        {
            k: out["residual"][k]
            for k in ("wins", "losses", "advantage", "median_contribution", "branch_used")
        },
    )
    print("decision", out["decision"])


if __name__ == "__main__":
    main()
