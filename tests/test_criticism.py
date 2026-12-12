import importlib.util
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from birn.criticism import design as dz
from birn.criticism import inference as inf
from birn.criticism import reduced as rd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "criticism" / "criticism_v1.json"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_event_layout():
    ev = rd.events_for_levels([0, 4, 8, 2])
    assert ev.shape == (1 + 4 * (1 + rd.SEGMENT_CYCLES + 1), 8)
    assert int(ev[:, rd.EV_CYC].sum()) == rd.N_CYCLES and int(ev[:, rd.EV_RPT].sum()) == 5
    assert len(rd.Q_IDX) == len(rd.INEFF_IDX) == 96 and len(rd.RPT_IDX) == 5
    assert rd.Q_CYCLES.size == 96


def test_relaxed_and_extensions_nest_the_textbook():
    mean, _ = rd.prior_arrays()
    ev = jnp.asarray(np.stack([rd.events_for_levels([1, 4, 7, 5])]))
    z = jnp.zeros((1, rd.N_LATENT))
    base = rd.simulate(jnp.asarray(mean), z, ev)
    relax = jnp.asarray(rd.RELAX_MEAN).at[3].set(np.log(1e-30))
    rel = rd.simulate(jnp.asarray(mean), z, ev, relax=relax)
    np.testing.assert_allclose(rel["L"], base["L"], atol=1e-12)
    on = tuple(True for _ in rd.EXTENSIONS)
    ext = rd.simulate(jnp.asarray(mean), z, ev, ext=jnp.zeros(len(rd.EXTENSIONS)), ext_on=on)
    np.testing.assert_allclose(ext["q"], base["q"], atol=1e-15)
    obs = rd.observables(base, jnp.asarray(mean), True)
    assert [o.shape for o in obs] == [(1, 96), (1, 96), (1, 5), (1, 5), (1, 5), (1, 5)]


def test_noise_estimate_and_misfit_null():
    rng = np.random.default_rng(0)
    cells = []
    for _ in range(4):
        q = 1.0 - 1e-4 * np.arange(96) + rng.normal(0, 5e-4, 96)
        eps = 2e-5 + rng.normal(0, 1e-5, 96)
        cells.append({"q": q, "eps": eps})
    noise = inf.estimate_noise(cells)
    assert abs(noise["q"] / 5e-4 - 1) < 0.15 and abs(noise["eps"] / 1e-5 - 1) < 0.15
    vals = [inf.block_misfit(rng.normal(size=(4, 96))) for _ in range(300)]
    assert abs(np.mean(vals)) < 0.3


def test_voltage_diagnostics_recover_synthetic_shifts():
    path = ROOT / "artifacts" / "criticism" / "ocp_okane2022.npz"
    if not path.exists():
        pytest.skip("OCP tables not generated (needs PyBaMM)")
    d = inf.Diagnostics(dict(np.load(path)))
    p0 = np.array([0.90, 0.27, 5.8, 8.7, 0.01])
    p1 = np.array([0.89, 0.272, 5.75, 8.7, 0.01])  # some lithium and NE loss
    curves = []
    for p in (p0, p1):
        q = np.linspace(0, 4.9, 80)
        curves.append((q, d._model(p, q)))
    out = d.analyse([c[0] for c in curves], [c[1] for c in curves])
    assert out["lam_ne"][1] == pytest.approx(1 - 5.75 / 5.8, abs=2e-3)


def test_designs_information_and_frozen_file():
    th = dz.prior_draws(1, 0)
    info = dz.cell_information(th, dz.all_sequences()[::400])
    np.testing.assert_allclose(info, np.swapaxes(info, -1, -2), atol=1e-6 * np.abs(info).max())
    for kind in ("d", "c"):
        _, values = dz.greedy(info, kind, 3)
        assert np.all(np.diff(values) >= -1e-9)
    cfg = json.loads(CONFIG.read_text())
    designs = json.loads((ROOT / "configs" / "criticism" / "criticism_v1_designs.json").read_text())
    for name in cfg["strategies"]:
        seqs = np.asarray(designs["strategies"][name]["sequences"])
        assert seqs.shape == (cfg["max_cells"], 4) and seqs.max() < len(rd.LEVELS)


def test_worlds_and_truth_sampling():
    sim = _load("criticism_simulate_t", "benchmarks/criticism/simulate.py")
    truth = _load("criticism_truth_t", "src/birn/criticism/truth.py")
    cfg = json.loads(CONFIG.read_text())
    ev, cal = sim.worlds(cfg, "evaluation"), sim.worlds(cfg, "calibration")
    assert len(ev) == 30 and len(cal) == 20
    assert not {w["seed"] for w in ev} & {w["seed"] for w in cal}
    a, b = truth.sample_world("cracking", 5), truth.sample_world("cracking", 5)
    assert a == b and not a["in_family"] and truth.sample_world("sei", 5)["in_family"]
    np.testing.assert_array_equal(truth.cell_multipliers(5, 2), truth.cell_multipliers(5, 4)[:2])


def test_decision_rule_compare():
    summ = _load("criticism_summary_t", "benchmarks/criticism/criticism_summary.py")
    a = np.array([1.0] * 8 + [0.0] * 2)
    b = np.array([0.0] * 8 + [0.0] * 2)
    assert summ.compare(a, b, True, None)["a_advantage"]
    assert not summ.compare(b, b, True, None)["a_advantage"]
    assert summ.compare(0.5 * np.ones(10) + 0.01 * np.arange(10), np.ones(10), False, 0.2)[
        "a_advantage"
    ]
