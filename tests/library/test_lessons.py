"""Every lesson runs offline, asserts its own reference, and writes its evidence."""

import math

import numpy as np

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
