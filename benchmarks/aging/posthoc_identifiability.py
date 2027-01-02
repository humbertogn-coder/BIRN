"""POST HOC analysis of aging-physics-v1 (not part of the frozen protocol or its rules).

1. Finite-sample Arrhenius slope of the per-cell multipliers in the 100-cell training pool:
   the activation energy that the pool itself implies when cell-to-cell variation is treated as
   independent of temperature.
2. Conditional vs marginal Fisher information of the activation energies for refits identical
   to the frozen runs (replicate 0, medium noise; 10, 25 and 100 cells): conditional = per-cell
   latents fixed (as in the frozen summary), marginal = latents free with their N(0, 1)
   training prior.

Usage: python benchmarks/aging/posthoc_identifiability.py
Output: artifacts/aging/aging-physics-v1/posthoc_identifiability.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location("aging_run", HERE / "run.py")
R = importlib.util.module_from_spec(_spec)
sys.modules["aging_run"] = R
_spec.loader.exec_module(R)

from birn.aging.fitting import train  # noqa: E402
from birn.aging.generator import GAS_CONSTANT, T_REF  # noqa: E402
from birn.aging.models import make_model  # noqa: E402

OUT = R.REPO / "artifacts" / "aging" / "aging-physics-v1"


def pool_slopes(cfg, sets):
    pool = sets["train"].conditions
    x = -1000.0 / GAS_CONSTANT * (1.0 / pool.temperature - 1.0 / T_REF)
    logm = np.log(pool.multipliers)
    return {
        name: float(np.polyfit(x, logm[:, j], 1)[0])
        for j, name in enumerate(("Ea_s", "Ea_p", "Ea_o"))
    }


def fisher(cfg, sets, rows, name, fraction):
    sigma = cfg["noise_levels"]["medium"]
    model = make_model(name)
    pool = R.noisy(cfg, sets["train"], "medium", 0, "train")
    data = pool.subset(R.subset_indices(cfg, fraction, 0, pool.n_cells))
    val = R.noisy(cfg, sets["val"], "medium", 0, "val")
    params, info = train(model, data, val, sets["val"].capacity, R.fit_config(cfg, name), seed=0)
    stored = next(
        r
        for r in rows
        if r["model"] == name
        and r["fraction"] == fraction
        and r["noise"] == "medium"
        and r["replicate"] == 0
    )
    flat, unravel = ravel_pytree(params["theta"])
    z0 = jnp.asarray(params["z"])
    n = z0.shape[0]
    cond, q, e = jnp.asarray(data.cond), jnp.asarray(data.q), jnp.asarray(data.eps)

    def residuals(x):
        th, z = unravel(x[: flat.size]), x[flat.size :].reshape(n, 3)
        pred = jax.vmap(model.simulate, in_axes=(None, 0, 0, None))(th, z, cond, data.n_cycles)
        return jnp.concatenate(
            [
                ((pred["Q"] - q) / sigma["capacity"]).ravel(),
                ((pred["eps"] - e) / sigma["inefficiency"]).ravel(),
                z.ravel(),
            ]
        )  # N(0, 1) training prior on the latents

    jac = np.asarray(jax.jacfwd(residuals)(jnp.concatenate([flat, z0.ravel()])))
    labels = R._labels(params["theta"]) + [f"z{i}" for i in range(3 * n)]
    used = np.linalg.norm(jac, axis=0) > 0
    jac, labels = jac[:, used], [lab for lab, u in zip(labels, used, strict=True) if u]
    info_matrix = jac.T @ jac
    p = sum(1 for lab in labels if not lab.startswith("z"))
    marginal = np.linalg.pinv(info_matrix, rcond=1e-15)[:p, :p]
    conditional = np.linalg.pinv(info_matrix[:p, :p], rcond=1e-15)
    names = {
        "Ea_s": "Ea_s",
        "Ea_p": "Ea_p",
        "Ea_o": "Ea_o",
        "Ea[0]": "Ea_s",
        "Ea[1]": "Ea_p",
        "Ea[2]": "Ea_o",
    }
    out = {}
    for i, lab in enumerate(labels[:p]):
        if lab in names:
            out[names[lab]] = {
                "conditional_se_kj": float(50 * np.sqrt(conditional[i, i])),
                "marginal_se_kj": float(50 * np.sqrt(marginal[i, i])),
            }
    return {
        "refit_identical_to_frozen_run": bool(
            abs(info["best_validation"] - stored["best_validation"]) < 1e-9
        ),
        "n_cells": int(n),
        "activation_energies": out,
    }


def main():
    cfg = json.loads(R.CONFIG.read_text())
    sets = R.build_sets(cfg, calibration=False)
    rows = R.read_rows(OUT)
    result = {"pool_arrhenius_slope_kj": pool_slopes(cfg, sets), "fisher": {}}
    print("pool slopes (kJ/mol):", result["pool_arrhenius_slope_kj"])
    for name in ("mechanistic", "birn_physics"):
        for fraction in (0.1, 0.25, 1.0):
            key = f"{name}|{fraction}"
            result["fisher"][key] = fisher(cfg, sets, rows, name, fraction)
            print(key, json.dumps(result["fisher"][key]), flush=True)
    (OUT / "posthoc_identifiability.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
