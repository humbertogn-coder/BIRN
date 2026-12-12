import numpy as np
import pytest

from birn.interrogation import generators as g


def test_schedules_and_levels():
    seqs = g.all_level_sequences()
    assert seqs.shape == (9**g.SEGMENTS, g.SEGMENTS)
    sched = g.schedule_from_levels([[0, 4, 8, 2]])
    assert sched.shape == (1, g.N_CYCLES, 3)
    seg = sched[0, :: g.SEGMENT_LENGTH]
    np.testing.assert_allclose(seg[:, 0] - 273.15, [10, 25, 40, 10])
    np.testing.assert_allclose(seg[:, 1], [0.3, 0.65, 1.0, 1.0])
    assert np.all(sched[..., 2] == g.DISCHARGE_RATE)
    assert g.target_schedules().shape == (len(g.TARGETS), g.TARGET_CYCLES, 3)


def test_worlds_are_reproducible_and_typed():
    a, b = g.sample_world("known", 7, "crosstalk"), g.sample_world("known", 7, "crosstalk")
    assert a["params"] == b["params"]
    assert a["plating"] and a["crosstalk"]
    nop = g.sample_world("known", 7, "no_plating")
    assert not nop["plating"] and not nop["crosstalk"]
    for kind in ("partial", "unknown"):
        w = g.sample_world(kind, 7)
        assert w["plating"] and not w["crosstalk"] and w["hypothesis"] is None
    with pytest.raises(ValueError):
        g.sample_world("other", 1)


def test_cell_multipliers_fixed_per_world_and_nested():
    m8 = g.cell_multipliers(3, 8)
    np.testing.assert_array_equal(g.cell_multipliers(3, 4), m8[:4])
    assert not np.allclose(g.cell_multipliers(4, 8), m8)
    with pytest.raises(ValueError):
        g.cell_multipliers(3, g.MAX_CELLS + 1)


@pytest.mark.parametrize("kind,hyp", [("known", "crosstalk"), ("unknown", None), ("partial", None)])
def test_lithium_bookkeeping(kind, hyp):
    w = g.sample_world(kind, 5, hyp)
    sched = g.schedule_from_levels([[8, 8, 6, 0], [4, 4, 4, 4]])
    out = g.simulate(w, sched, g.cell_multipliers(5, 2))
    phi = 1.0 / (1.0 + np.exp(-w["params"]["logit_phi"])) if w["crosstalk"] else 0.0
    lost = (
        (out["s"][:, -1] - g.S0)
        + out["D"][:, -1]
        + phi * out["ox"].sum(axis=1)
        + out["extra"].sum(axis=1)
    )
    np.testing.assert_allclose(out["Q"][:, -1] + lost, 1.0, atol=1e-12)
    assert np.all(np.diff(out["Q"], axis=1) <= 0)
    assert np.all(out["eps"] > 0)


def test_unknown_mechanism_is_hot_only():
    w = g.sample_world("unknown", 5)
    cold = g.simulate(w, g.schedule_from_levels([[1, 1, 1, 1]]))["extra"].sum()
    hot = g.simulate(w, g.schedule_from_levels([[7, 7, 7, 7]]))["extra"].sum()
    assert hot > 20 * cold
    assert (
        g.simulate(g.sample_world("known", 5, "base"), g.schedule_from_levels([[7, 7, 7, 7]]))[
            "extra"
        ].sum()
        == 0.0
    )
