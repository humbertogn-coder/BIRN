"""aging-physics-v1: frozen configuration, data separation and the pre-registered rules."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks" / "aging"))


def _load(name, filename):
    """Load a benchmark module under a unique name (the plant benchmark also has run.py)."""
    spec = importlib.util.spec_from_file_location(name, REPO / "benchmarks" / "aging" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


aging_run = _load("aging_run", "run.py")
aging_summary = _load("aging_summary", "aging_summary.py")

CFG = json.loads((REPO / "configs" / "aging" / "aging_physics_v1.json").read_text())


def test_design_and_jobs():
    jobs = aging_run.all_jobs(CFG)
    assert len(jobs) == 7 * (6 + 1 + 1) * 5 + 3 * 5
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert len(CFG["replicates"]) >= 5
    assert set(CFG["models"]) == set(aging_summary.MODELS)


def test_learning_rates_were_fixed_for_every_adam_model():
    for name, spec in CFG["models"].items():
        if spec["optimizer"] == "adam":
            assert spec["learning_rate"] in CFG["learning_rate_selection"]["grid"], name


def test_subsets_are_nested_and_calibration_data_is_separate():
    for rep in CFG["replicates"]:
        previous = set()
        for f in CFG["fractions"]:
            idx = set(aging_run.subset_indices(CFG, f, rep, 100).tolist())
            assert previous <= idx
            previous = idx
        assert len(aging_run.subset_indices(CFG, 0.01, rep, 100)) == 1
    main = aging_run.build_sets(CFG, calibration=False)
    cal = aging_run.build_sets(CFG, calibration=True)
    for name in main:
        assert not np.allclose(main[name].conditions.temperature, cal[name].conditions.temperature)


def test_noise_streams_differ_between_sets_replicates_and_levels():
    sets = aging_run.build_sets(CFG, calibration=False)
    a = aging_run.noisy(CFG, sets["id"], "medium", 0, "id").q - sets["id"].capacity
    b = aging_run.noisy(CFG, sets["id"], "medium", 1, "id").q - sets["id"].capacity
    c = aging_run.noisy(CFG, sets["val"], "medium", 0, "val").q[:10] - sets["val"].capacity
    assert not np.allclose(a, b) and not np.allclose(a[:10], c)


def rows_for(model, fraction, test_set, vals, noise="medium"):
    return [
        {
            "model": model,
            "noise": noise,
            "fraction": fraction,
            "replicate": r,
            "failed": False,
            "test": {test_set: {"capacity_rmse_pp": v}},
        }
        for r, v in enumerate(vals)
    ]


def test_advantage_rule():
    adv = aging_summary.advantage
    assert adv([0.7] * 5, [1.0] * 5)["advantage"]
    assert not adv([0.85] * 5, [1.0] * 5)["advantage"]  # only 15 % better
    assert not adv([0.1, 0.1, 0.1, 2.0, 2.0], [1.0] * 5)["advantage"]  # 3 of 5 wins
    assert not adv([0.5, 0.5, 0.5, 0.5, None], [1.0] * 5)["advantage"]  # failed run = inf
    assert adv([0.5] * 5, [None] * 5)["advantage"]  # rival failed


def test_e1_uses_the_best_black_box_per_fraction():
    rows = []
    for f in (0.01, 0.05, 0.10):
        rows += rows_for("birn_physics", f, "id", [0.5] * 5)
        rows += rows_for("gru", f, "id", [1.0] * 5)
        rows += rows_for("lstm", f, "id", [0.55 if f == 0.10 else 2.0] * 5)
        rows += rows_for("neural_ode", f, "id", [3.0] * 5)
    e1 = aging_summary.decide(rows)["E1_data_efficiency"]
    assert e1["comparisons"]["0.1"]["rival"] == "lstm"
    assert not e1["comparisons"]["0.1"]["advantage"]
    assert e1["comparisons"]["0.01"]["advantage"] and e1["supported"]
