"""Leakage checks for the Phase 4b forecasting protocol (synthetic stand-in cells)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "batteries"))
import phase4b_sakuu_forecast as p4b


def _cell(seed: int, n: int = 300) -> dict:
    rng = np.random.default_rng(seed)
    r = np.arange(1, n + 1)
    retention = 100.0 - 0.03 * r * (1 + 0.2 * seed) + 0.2 * rng.standard_normal(n)
    inefficiency = 0.1 + 0.0005 * r + 0.02 * rng.standard_normal(n)
    inefficiency[:19] = np.nan
    return {
        "cell_id": f"S{seed}",
        "group": "S",
        "j": 1.0 + 0.5 * (seed % 2),
        "n": n,
        "retention": retention,
        "inefficiency": inefficiency,
    }


def _altered(cell: dict, k: int) -> dict:
    changed = {
        **cell,
        "retention": cell["retention"].copy(),
        "inefficiency": cell["inefficiency"].copy(),
    }
    changed["retention"][k:] -= 30.0
    changed["inefficiency"][k:] += 5.0
    return changed


def test_forecasts_do_not_depend_on_the_held_out_cells_future():
    train = [_cell(s) for s in range(1, 8)]
    test = _cell(0)
    k, length = 50, 300
    for target in p4b.TARGETS:
        a = p4b.predict_simple(train, test, target, k, length)
        b = p4b.predict_simple(train, _altered(test, k), target, k, length)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(
            p4b.ridge_features(test, target, k), p4b.ridge_features(_altered(test, k), target, k)
        )
        ridge_a = p4b.predict_ridge(
            train, [test], target, k, length, {"alphas": [1.0], "min_cells_per_horizon": 5}
        )
        ridge_b = p4b.predict_ridge(
            train,
            [_altered(test, k)],
            target,
            k,
            length,
            {"alphas": [1.0], "min_cells_per_horizon": 5},
        )
        np.testing.assert_array_equal(ridge_a[0], ridge_b[0])


def test_derived_inefficiency_offset_uses_observed_cycles_only():
    cell = _cell(3)
    capacity = np.linspace(1.0, 0.9, 300)
    a = p4b.derived_inefficiency(capacity, cell, 50)
    b = p4b.derived_inefficiency(capacity, _altered(cell, 50), 50)
    np.testing.assert_array_equal(a, b)


def test_folds_are_group_disjoint():
    cells = [{"cell_id": f"G{g}_Cell{i}", "group": f"G{g}"} for g in (1, 2, 3) for i in (1, 2)]
    for name, test_idx in p4b.folds(cells, "leave_one_group_out"):
        assert all(cells[i]["group"] == name for i in test_idx)
        assert all(c["group"] != name for i, c in enumerate(cells) if i not in test_idx)
    assert len(p4b.folds(cells, "leave_one_cell_out")) == 6


def test_cell_errors_cover_only_forecast_cycles():
    cell = _cell(1)
    prediction = cell["retention"].copy()
    prediction[:50] += 100.0  # errors inside the observed window must not count
    assert p4b.cell_errors(cell, "retention", prediction, 50, 450)["rmse"] == 0.0
    assert p4b.cell_errors(cell, "retention", prediction, 50, 450)["n_forecast"] == 250
