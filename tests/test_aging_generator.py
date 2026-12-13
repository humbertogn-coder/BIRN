"""Synthetic ageing generator: conservation, closed forms and mechanism signatures."""

import numpy as np
import pytest

from birn.aging.generator import (
    REST_HOURS,
    S0,
    S_REF,
    TRUE_PARAMETERS,
    Conditions,
    add_noise,
    arrhenius,
    make_cell_set,
    simulate_cells,
)

P = TRUE_PARAMETERS


def conditions(t_c=(25.0, 10.0, 45.0), ic=(0.5, 1.0, 1.5), idis=(0.8, 0.6, 1.0), mult=None):
    n = len(t_c)
    m = np.ones((n, 3)) if mult is None else np.asarray(mult)
    return Conditions(np.asarray(t_c) + 273.15, np.asarray(ic), np.asarray(idis), m)


def test_lithium_is_conserved_and_capacity_is_cyclable_lithium():
    cells = simulate_cells(
        conditions(mult=[[1.0, 1.0, 1.0], [1.5, 2.0, 0.5], [0.7, 1.0, 3.0]]), 400
    )
    total = cells.capacity + cells.sei + cells.dead
    np.testing.assert_allclose(total, 1.0 + S0, rtol=0, atol=1e-14)
    assert np.all(np.diff(cells.capacity, axis=1) < 0)


def test_sei_has_the_closed_form_square_root_law():
    cond = conditions()
    cells = simulate_cells(cond, 300)
    dt = 1 / cond.charge_rate + 1 / cond.discharge_rate + REST_HOURS
    c = P["k_s"] * arrhenius(cond.temperature, P["Ea_s"])
    n = np.arange(1, 301)
    expected = np.sqrt(S0**2 + 2 * c[:, None] * dt[:, None] * n[None, :])
    np.testing.assert_allclose(cells.sei, expected, rtol=1e-12)


def test_inefficiency_bookkeeping():
    cond = conditions()
    cells = simulate_cells(cond, 50)
    q_prev = np.concatenate([np.ones((3, 1)), cells.capacity[:, :-1]], axis=1)
    loss = q_prev - cells.capacity
    expected = (loss + cells.oxidation) / (q_prev + cells.oxidation)
    np.testing.assert_allclose(cells.inefficiency, expected, rtol=1e-12)
    assert np.all(cells.inefficiency > 0)


def test_mechanism_signatures_temperature_and_current():
    # First-cycle dead lithium follows I_c^alpha and the inverse (negative-Ea) Arrhenius law.
    cells = simulate_cells(conditions(t_c=(25.0, 25.0, 5.0), ic=(0.5, 1.0, 0.5)), 1)
    dead = cells.dead[:, 0]
    np.testing.assert_allclose(dead[1] / dead[0], 2.0 ** P["alpha"], rtol=1e-12)
    np.testing.assert_allclose(dead[2] / dead[0], arrhenius(278.15, P["Ea_p"]), rtol=1e-12)
    np.testing.assert_allclose(dead[0], P["k_p"] * 0.25 * S0 / S_REF, rtol=1e-12)
    assert arrhenius(278.15, P["Ea_p"]) > 1.0  # plating faster when cold
    # Oxidation is proportional to the charge time and to E; it costs no lithium.
    hot = simulate_cells(conditions(t_c=(45.0,), ic=(0.5,), idis=(0.8,)), 200)
    assert np.all(np.diff(hot.electrolyte) < 0) and np.all(hot.electrolyte >= 0)
    no_ox = simulate_cells(conditions(t_c=(45.0,), ic=(0.5,), idis=(0.8,), mult=[[1, 1, 0]]), 200)
    np.testing.assert_allclose(no_ox.capacity, hot.capacity, rtol=0, atol=1e-15)
    assert np.all(hot.inefficiency > no_ox.inefficiency)


def test_cell_sets_shifts_and_unmodelled_mechanism():
    spec = {
        "n_cells": 30,
        "temperature_c": [[0, 8], [42, 50]],
        "charge_rate": [0.3, 1.0],
        "discharge_rate": [0.5, 1.0],
        "log_multiplier_sd": 0.0,
        "shifted_mechanism": [0, 1, 2],
        "shift_factor": 3.0,
    }
    cells = make_cell_set(spec, 100, seed=4)
    t = cells.conditions.temperature - 273.15
    assert np.sum(t < 10) == 15 and np.sum(t > 40) == 15
    shifted = cells.extra["shifted_mechanism"]
    for mech in range(3):
        np.testing.assert_allclose(cells.conditions.multipliers[shifted == mech, mech], 3.0)
    base = make_cell_set({**spec, "lam": [0.4, 0.4]}, 100, seed=4)
    same = make_cell_set(spec, 100, seed=4)
    assert np.all(base.capacity <= same.capacity + 1e-15)
    q_am = 1 - 0.4 * (np.arange(1, 101) / 100) ** 3
    np.testing.assert_allclose(base.capacity, np.minimum(same.capacity, q_am[None, :]))


def test_noise_is_seeded_and_has_the_requested_scale():
    cells = make_cell_set(
        {
            "n_cells": 50,
            "temperature_c": [[15, 35]],
            "charge_rate": [0.3, 1.0],
            "discharge_rate": [0.5, 1.0],
            "log_multiplier_sd": 0.2,
        },
        600,
        seed=1,
    )
    q1, e1 = add_noise(cells, 0.003, 1e-4, seed=9)
    q2, e2 = add_noise(cells, 0.003, 1e-4, seed=9)
    np.testing.assert_array_equal(q1, q2)
    np.testing.assert_array_equal(e1, e2)
    assert np.std(q1 - cells.capacity) == pytest.approx(0.003, rel=0.02)
    assert np.std(e1 - cells.inefficiency) == pytest.approx(1e-4, rel=0.02)
