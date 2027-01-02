"""Aggregation, pre-registered decision rules and figures for aging-physics-v1.

The decision rules below are part of the frozen protocol (docs/AGING_PROTOCOL.md §7) and
were committed before any test-set evaluation. Figures and tables only read the results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from birn.aging.generator import TRUE_PARAMETERS
from birn.provenance import run_metadata, write_manifest

REPO = Path(__file__).resolve().parents[2]
MODELS = ("birn_physics", "mechanistic", "pinn", "semi_empirical", "neural_ode", "gru", "lstm")
BLACK_BOX = ("gru", "lstm", "neural_ode")
PHYSICAL = ("birn_physics", "mechanistic", "pinn", "semi_empirical")
SCARCE = (0.01, 0.05, 0.10)
EXTRAPOLATION = ("temperature", "current", "kinetics")
TRUE_EA = {
    "Ea_s": TRUE_PARAMETERS["Ea_s"],
    "Ea_p": TRUE_PARAMETERS["Ea_p"],
    "Ea_o": TRUE_PARAMETERS["Ea_o"],
}
EA_TOLERANCE = {"Ea_s": 5.0, "Ea_p": 10.0, "Ea_o": 5.0}
RULE = {"relative": 0.20, "wins": 4, "non_inferior": 1.20, "share": 0.05, "oxidation": 0.20}


# ================================================================================ access
def values(rows, model, noise, fraction, test_set, metric="capacity_rmse_pp"):
    """Metric per replicate (sorted by replicate), ``None`` for failed runs."""
    out = {}
    for row in rows:
        if row["model"] != model or row["noise"] != noise:
            continue
        if model != "oracle" and row["fraction"] != fraction:
            continue
        if row.get("failed") or "test" not in row:
            out[row["replicate"]] = None
            continue
        out[row["replicate"]] = row["test"].get(test_set, {}).get(metric)
    return [out[r] for r in sorted(out)]


def stats(vals):
    finite = [v for v in vals if v is not None and np.isfinite(v)]
    if not finite:
        return {"mean": None, "sd": None, "n": 0, "values": vals}
    return {
        "mean": float(np.mean(finite)),
        "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
        "n": len(finite),
        "values": vals,
    }


def advantage(a_vals, b_vals):
    """Pre-registered rule: A clearly better than B (20 % lower mean, >= 4 of 5 paired wins)."""
    if len(a_vals) != len(b_vals) or not a_vals:
        return {"status": "incomplete"}
    # A failed run (None) counts as an infinite error for that model.
    a = np.array([np.inf if v is None else v for v in a_vals])
    b = np.array([np.inf if v is None else v for v in b_vals])
    wins = int(np.sum(a < b))
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    if np.isfinite(mean_b) and mean_b > 0:
        ratio = mean_a / mean_b
    else:  # the rival failed: any finite result of A counts as a ratio of 0
        ratio = 0.0 if np.isfinite(mean_a) else float("nan")
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "ratio": ratio,
        "wins": wins,
        "n": len(a),
        "advantage": bool(
            np.isfinite(ratio) and ratio <= 1.0 - RULE["relative"] and wins >= RULE["wins"]
        ),
    }


def best_black_box(rows, noise, fraction, test_set):
    means = {m: stats(values(rows, m, noise, fraction, test_set))["mean"] for m in BLACK_BOX}
    means = {m: v for m, v in means.items() if v is not None}
    return min(means, key=means.get) if means else None


# ================================================================================ decisions
def decide(rows, subject="birn_physics"):
    """Endpoints E1-E5 of docs/AGING_PROTOCOL.md §7 for one physical model."""
    out = {}

    def vs_black_box(noise, fraction, test_set):
        rival = best_black_box(rows, noise, fraction, test_set)
        if rival is None:
            return {"status": "incomplete"}
        res = advantage(
            values(rows, subject, noise, fraction, test_set),
            values(rows, rival, noise, fraction, test_set),
        )
        res["rival"] = rival
        return res

    e1 = {str(f): vs_black_box("medium", f, "id") for f in SCARCE}
    out["E1_data_efficiency"] = {
        "comparisons": e1,
        "supported": sum(c.get("advantage", False) for c in e1.values()) >= 2,
    }
    e2 = {f"{s}@{f}": vs_black_box("medium", f, s) for s in EXTRAPOLATION for f in (0.10, 1.0)}
    out["E2_extrapolation"] = {
        "comparisons": e2,
        "supported": sum(c.get("advantage", False) for c in e2.values()) >= 4,
    }
    e3 = {}
    for f in (0.10, 1.0):
        params = [
            r["parameters"]
            for r in rows
            if r["model"] == subject
            and r["noise"] == "medium"
            and r["fraction"] == f
            and not r.get("failed")
            and "parameters" in r
        ]
        if not params:
            e3[str(f)] = {"status": "incomplete"}
            continue
        ea_err = {k: float(np.mean([abs(p[k] - TRUE_EA[k]) for p in params])) for k in TRUE_EA}
        share = stats(values(rows, subject, "medium", f, "id", "sei_share_abs_error"))["mean"]
        ox = stats(values(rows, subject, "medium", f, "id", "oxidation_total_rel_error"))["mean"]
        checks = {
            "activation_energies": all(ea_err[k] <= EA_TOLERANCE[k] for k in TRUE_EA),
            "sei_share": share is not None and share <= RULE["share"],
            "oxidation_total": ox is not None and ox <= RULE["oxidation"],
        }
        e3[str(f)] = {
            "ea_abs_error": ea_err,
            "sei_share_abs_error": share,
            "oxidation_total_rel_error": ox,
            "checks": checks,
            "supported": all(checks.values()),
        }
    out["E3_mechanism_recovery"] = {
        "by_fraction": e3,
        "supported_full_data": e3.get("1.0", {}).get("supported", False),
        "supported_scarce_data": e3.get("0.1", {}).get("supported", False),
    }
    e4 = {lvl: vs_black_box(lvl, 0.10, "id") for lvl in ("low", "high")}
    out["E4_noise_robustness"] = {
        "comparisons": e4,
        "supported": all(c.get("advantage", False) for c in e4.values()),
    }
    if subject == "birn_physics":
        e5 = {}
        for s in ("id", *EXTRAPOLATION):
            for f in (0.10, 1.0):
                a = values(rows, subject, "medium", f, s)
                b = values(rows, "mechanistic", "medium", f, s)
                res = advantage(a, b)
                res["non_inferior"] = bool(res.get("ratio", np.inf) <= RULE["non_inferior"])
                e5[f"{s}@{f}"] = res
        out["E5_vs_mechanistic"] = {
            "comparisons": e5,
            "adds_value": any(c.get("advantage", False) for c in e5.values()),
            "non_inferior": all(c.get("non_inferior", False) for c in e5.values()),
        }
    return out


# ================================================================================== tables
def error_tables(rows, cfg):
    tables = {}
    for block in cfg["design"]:
        noise = block["noise"]
        for s in cfg["test_sets"]:
            table = {}
            for m in MODELS:
                table[m] = {str(f): stats(values(rows, m, noise, f, s)) for f in block["fractions"]}
            table["oracle"] = stats(values(rows, "oracle", noise, None, s))
            tables[f"{noise}|{s}"] = table
    return tables


def recovery_table(rows):
    out = {}
    for m in PHYSICAL:
        for noise, fractions in (
            ("medium", (0.01, 0.05, 0.10, 0.25, 0.50, 1.0)),
            ("low", (0.10,)),
            ("high", (0.10,)),
        ):
            for f in fractions:
                params = [
                    r["parameters"]
                    for r in rows
                    if r["model"] == m
                    and r["noise"] == noise
                    and r["fraction"] == f
                    and not r.get("failed")
                    and "parameters" in r
                ]
                if not params:
                    continue
                entry = {}
                for k in ("Ea_s", "Ea_p", "Ea_o", "alpha"):
                    v = np.array([p[k] for p in params])
                    entry[k] = {
                        "mean": float(v.mean()),
                        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "values": v.tolist(),
                    }
                for k in (
                    "sei_share_abs_error",
                    "oxidation_total_rel_error",
                    "lli_sei_abs_error_pp",
                    "lli_plating_abs_error_pp",
                ):
                    entry[k] = {
                        s: stats(values(rows, m, noise, f, s, k))["mean"]
                        for s in ("id", "temperature", "current", "kinetics")
                    }
                out[f"{m}|{noise}|{f}"] = entry
    return out


def fisher_table(rows):
    out = {}
    for m in ("mechanistic", "birn_physics"):
        for r in rows:
            if r["model"] != m or "fisher" not in r:
                continue
            key = f"{m}|{r['noise']}|{r['fraction']}"
            fisher = r["fisher"]
            se = fisher["standard_errors"]
            ea_keys = [k for k in se if k.startswith("Ea")]
            entry = out.setdefault(key, {"condition_number": [], "se_kj": {}, "weakest": []})
            entry["condition_number"].append(fisher["condition_number"])
            for k in ea_keys:
                entry["se_kj"].setdefault(k, []).append(50.0 * se[k])
            entry["weakest"].append(fisher["weakest_direction"])
    for entry in out.values():
        entry["condition_number_median"] = float(np.median(entry["condition_number"]))
        entry["se_kj_median"] = {k: float(np.median(v)) for k, v in entry["se_kj"].items()}
    return out


def cost_table(rows):
    out = {}
    for m in MODELS:
        sel = [r for r in rows if r["model"] == m and not r.get("failed") and "test" in r]
        if not sel:
            continue
        by_fraction = {}
        for f in sorted({r["fraction"] for r in sel}):
            rs = [r for r in sel if r["fraction"] == f and r["noise"] == "medium"]
            if rs:
                by_fraction[str(f)] = float(np.mean([r["train_wall_s"] for r in rs]))
        out[m] = {
            "train_wall_s_by_fraction": by_fraction,
            "eval_wall_s_mean": float(np.mean([r["eval_wall_s"] for r in sel])),
            "n_global_parameters": sel[0]["n_global_parameters"],
            "latent_dim": sel[0]["latent_dim"],
            "n_clipped_predictions": int(
                sum(sum(t.get("n_clipped_capacity", 0) for t in r["test"].values()) for r in sel)
            ),
            "n_runs": len(sel),
            "n_failed": sum(1 for r in rows if r["model"] == m and r.get("failed")),
        }
    return out


def main(cfg, out: Path, rows):
    decisions = {m: decide(rows, m) for m in PHYSICAL}
    summary = {
        "n_rows": len(rows),
        "decisions": decisions,
        "errors": error_tables(rows, cfg),
        "recovery": recovery_table(rows),
        "fisher": fisher_table(rows),
        "cost": cost_table(rows),
    }
    write_manifest(out / "summary.json", metadata=run_metadata(REPO), config=cfg, **summary)
    d = decisions["birn_physics"]
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "comparisons"} for k, v in d.items()},
            indent=1,
            default=float,
        )
    )
    try:
        import aging_figures

        aging_figures.make(cfg, summary, out)
    except ImportError:
        pass
    return summary
