"""Every lesson runs offline, asserts its own reference, and writes its evidence."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tolerances import ANALYTIC_ATOL, PLANT_EXACT_ATOL


def test_01_pulse_matches_the_published_numbers(lesson, tmp_path):
    states = lesson("01_pulse").main(out=tmp_path)
    np.testing.assert_allclose(
        states[-1], [0.1170196443, 0.2386512185], atol=PLANT_EXACT_ATOL, rtol=0
    )
    table = np.loadtxt(tmp_path / "01_pulse.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 2:4], states)


def test_01_pulse_equal_rates_give_equal_columns(lesson):
    states = lesson("01_pulse").main(slow_rate=1.0)
    np.testing.assert_array_equal(states[:, 0], states[:, 1])


def test_02_batch(lesson, tmp_path):
    result = lesson("02_batch").main(out=tmp_path)
    assert abs(result["c_A_end"] - math.exp(-2)) < ANALYTIC_ATOL
    assert abs(result["n_A_left_V2"] - 1 / 3) < 1e-5
    assert (tmp_path / "02_batch.csv").exists()


def test_03_exchange(lesson, tmp_path):
    concentrations = lesson("03_exchange").main(out=tmp_path)
    np.testing.assert_allclose(concentrations[10], [0.366525, 0.316738], atol=1e-6)
    np.testing.assert_allclose(concentrations[-1], 1 / 3, atol=1e-5)
    equal = lesson("03_exchange").main(right_volume=1.0)
    np.testing.assert_allclose(equal[-1], 0.5, atol=1e-5)


def test_04_cascade(lesson, tmp_path):
    table = lesson("04_cascade").main(out=tmp_path)
    spread = [table[name]["variance"] for name in ("1 tank", "4 tanks", "16 tanks")]
    np.testing.assert_allclose(spread, [16.0, 4.0, 1.0], rtol=1e-3)
    np.testing.assert_allclose([row["mean"] for row in table.values()], 4.0, rtol=1e-3)
    assert table["exact delay"]["peak_share"] == 1.0
    assert (tmp_path / "04_cascade.csv").exists()


def test_05_edit_graph(lesson, tmp_path, capsys):
    module = lesson("05_edit_graph")
    result = module.main(out=tmp_path)
    assert np.argmax(result["after"][:, 1]) > np.argmax(result["before"][:, 1])
    assert "Did you mean 'slow'" in capsys.readouterr().out
    assert (tmp_path / "05_after" / "config.json").exists()
    same = module.main(stages=1)
    np.testing.assert_allclose(same["after"], same["before"], atol=PLANT_EXACT_ATOL, rtol=0)


def test_06_fit_memory(lesson, tmp_path):
    comparison = lesson("06_fit_memory").main(out=tmp_path)
    assert all(row["status"] == "ok" for row in comparison.rows) and len(comparison.rows) == 6
    assert (tmp_path / "06_comparison" / "comparison.csv").exists()
    lesson("06_fit_memory").main(slow_rate=0.5)


def test_07_identifiability(lesson, tmp_path):
    module = lesson("07_identifiability")
    results = module.main(out=tmp_path)
    assert all(row["interval"] == (None, None) for row in results["settled"])
    for name in ("transient", "pulses"):
        for row in results[name]:
            low, high = row["interval"]
            assert 0.2 < low < row["best"] < high < 0.3
        assert abs(results["coverage"][name] - 0.95) < 0.02
    # Near the optimum the interval is +/- 1.96 closed-form standard errors.
    width = np.mean([np.subtract(*row["interval"][::-1]) for row in results["transient"]])
    assert width == pytest.approx(2 * 1.96 * results["transient_standard_error"], rel=0.1)
    assert min(results["pulse_rmse_of_equal_fits"]) > 0.1
    assert (tmp_path / "07_identifiability.csv").exists()
    fast = module.main(true_rate=5.0)  # settles before the first reading: no upper limit
    assert all(row["interval"][1] is None for row in fast["transient"])


def test_08_train_dynamics(lesson, tmp_path):
    module = lesson("08_train_dynamics")
    results = module.main(seeds=(1,), out=tmp_path)  # the development seed, not the protocol
    assert results["verdicts"]["mixture", "guess"][0]
    assert not results["verdicts"]["mixture", "eight_fixed"][0]
    assert not results["verdicts"]["shift", "eight_taps"][0]
    for record, rate in zip(
        sorted(results["estimates"]["mixture", 1], key=lambda e: e["value"]),
        sorted(module.TRUE_RATES),
        strict=True,
    ):
        assert record["low"] < rate < record["high"]
    assert not results["warnings"]["mixture", 1] and results["warnings"]["shift", 1]
    assert (tmp_path / "08_mixture_1" / "comparison.csv").exists()


def test_08_constants_are_the_frozen_protocol(lesson):
    module = lesson("08_train_dynamics")
    path = Path(__file__).resolve().parents[2] / "configs/library/library_trained_v2.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    trained = config["models"]["trained"]
    assert list(module.SEEDS) == config["data"]["seeds"]
    assert module.NOISE == config["data"]["noise"] and module.EPISODES == config["data"]["episodes"]
    assert list(module.GUESS) == trained["initial_rates"] and module.STARTS == trained["starts"]
    assert module.ALPHA == 1e-3
