"""Ageing-study fitting: context-only latent inference, priors, clipping, metrics, training."""

import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from birn.aging.fitting import (
    PRIOR_SD_FLOOR,
    CellData,
    FitConfig,
    clip_predictions,
    evaluate,
    forecast,
    latent_prior_sd,
    train,
)
from birn.aging.generator import TRUE_PARAMETERS, add_noise, make_cell_set
from birn.aging.models import MechanisticModel, make_model

SPEC = {
    "temperature_c": [[15, 35]],
    "charge_rate": [0.3, 1.0],
    "discharge_rate": [0.5, 1.0],
    "log_multiplier_sd": 0.2,
}


def dataset(n, seed, n_cycles=120):
    cells = make_cell_set({**SPEC, "n_cells": n}, n_cycles, seed)
    q, e = add_noise(cells, 0.003, 1e-4, seed + 1)
    c = cells.conditions
    return cells, CellData(np.stack([c.temperature, c.charge_rate, c.discharge_rate], 1), q, e)


CFG = FitConfig(context=30, context_steps=100, pinn_adapt_steps=20, steps=40, eval_every=20)


@pytest.mark.parametrize("name", ["mechanistic", "pinn", "gru"])
def test_forecasts_use_only_the_context(name):
    _cells, data = dataset(4, 11)
    model = make_model(name)
    theta = model.init(
        jax.random.PRNGKey(0),
        {"lli": 0.03, "eps_mean": 3e-4, "ic": 0.6, "dt": 4.0, "n_cycles": 120, "q_mean": 0.98},
    )
    params = {"theta": theta}
    if model.kind == "latent":
        params["z"] = np.zeros((5, 3))
    base, _ = forecast(model, params, data, CFG)
    q = data.q.copy()
    q[:, 30:] += 0.5
    changed, _ = forecast(model, params, CellData(data.cond, q, data.eps), CFG)
    np.testing.assert_array_equal(base["Q"], changed["Q"])


def test_latent_prior_scale_rules():
    assert latent_prior_sd({"theta": {}}) is None
    np.testing.assert_array_equal(latent_prior_sd({"z": np.zeros((2, 3))}), np.ones(3))
    z = np.array([[0.1, 0.0, 2.0], [-0.1, 0.0, -2.0], [0.1, 0.0, 2.0]])
    np.testing.assert_allclose(latent_prior_sd({"z": z}), [0.1, PRIOR_SD_FLOOR, 2.0])


def test_oracle_context_fit_recovers_latents_without_noise():
    cells = make_cell_set({**SPEC, "n_cells": 5}, 120, 3)
    c = cells.conditions
    data = CellData(
        np.stack([c.temperature, c.charge_rate, c.discharge_rate], 1),
        cells.capacity,
        cells.inefficiency,
    )
    model = MechanisticModel()
    params = {"theta": model.true_parameters(TRUE_PARAMETERS)}
    cfg = FitConfig(context=60, context_steps=600)
    pred, z = forecast(model, params, data, cfg, prior_sd=np.full(3, 10.0))
    metrics = evaluate(pred, cells, 60, z)
    assert metrics["capacity_rmse_pp"] < 0.01
    np.testing.assert_allclose(z[:, 0], np.log(c.multipliers[:, 0]), atol=0.02)


def test_clipping_and_metrics():
    cells, _ = dataset(3, 5)
    perfect = {
        "Q": cells.capacity.copy(),
        "eps": cells.inefficiency.copy(),
        "sei": cells.sei,
        "dead": cells.dead,
        "ox": cells.oxidation,
    }
    m = evaluate(perfect, cells, 30)
    assert m["capacity_rmse_pp"] == 0.0 and m["sei_share_abs_error"] == 0.0
    assert m["oxidation_total_rel_error"] == 0.0 and m["n_clipped_capacity"] == 0
    bad = dict(perfect)
    bad["Q"] = perfect["Q"].copy()
    bad["Q"][0, 50:] = np.inf
    clipped, n = clip_predictions(bad)
    assert n == 70 and np.all(np.isfinite(clipped["Q"])) and clipped["Q"].max() <= 1.2
    m = evaluate(bad, cells, 30)
    assert not m["finite"] and np.isfinite(m["capacity_rmse_pp"])


@pytest.mark.parametrize(("name", "optimizer"), [("mechanistic", "lbfgs"), ("gru", "adam")])
def test_training_returns_the_best_validation_parameters(name, optimizer):
    _cells, data = dataset(6, 21)
    vcells, val = dataset(3, 22)
    cfg = FitConfig(
        context=30,
        context_steps=50,
        steps=60,
        eval_every=20,
        optimizer=optimizer,
        learning_rate=1e-2,
    )
    _params, info = train(make_model(name), data, val, vcells.capacity, cfg, seed=0)
    assert not info["failed"] and info["best_step"] in (20, 40, 60)
    assert info["best_validation"] == min(h[2] for h in info["history"])


def test_fisher_summary_at_the_true_parameters():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "aging" / "run.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("aging_run", path)
    aging_run = importlib.util.module_from_spec(spec)
    sys.modules["aging_run"] = aging_run
    spec.loader.exec_module(aging_run)

    cells, data = dataset(8, 31, n_cycles=200)
    model = MechanisticModel()
    params = {
        "theta": model.true_parameters(TRUE_PARAMETERS),
        "z": np.log(cells.conditions.multipliers),
    }
    out = aging_run.fisher_summary(model, params, data, {"capacity": 0.003, "inefficiency": 1e-4})
    assert out["n_parameters"] == 8 and out["condition_number"] > 1
    assert all(np.isfinite(v) for v in out["standard_errors"].values())
