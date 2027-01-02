"""Tests for forecast-v1: layout, leakage of the early window, model sanity."""

import numpy as np
import pytest

from birn.forecast import baselines as B
from birn.forecast import data as D
from birn.forecast import fleet as F


def _fake_cells(n=4, seed=0):
    rng = np.random.default_rng(seed)
    cells = []
    for i in range(n):
        q = 1.0 - 0.003 * np.sqrt(np.arange(D.N_CYCLES) + 1) - 1e-4 * np.arange(D.N_CYCLES)
        cells.append(
            {
                "seed": i,
                "kind": "id",
                "params": {},
                "temps": rng.uniform(10, 40, 5),
                "rates": rng.uniform(0.3, 1.0, 5),
                "q": q,
                "eps": np.r_[np.full(D.N_CYCLES - 1, 2e-4), np.nan],
                "rpt": np.linspace(1.01, 0.93, 6),
            }
        )
    return [
        D.add_noise(c, {"capacity_ah": 0.0025, "inefficiency": 1e-5}, i)
        for i, c in enumerate(cells)
    ]


def test_layout():
    assert D.N_EVENTS == 261 and D.EARLY_EVENTS == 53
    assert len(D.CYC_EVENTS) == D.N_CYCLES and len(D.RPT_EVENTS) == 6
    assert D.CYC_EVENTS[D.EARLY_CYCLES] >= D.EARLY_EVENTS
    assert D.RPT_EVENTS[1] == D.EARLY_EVENTS - 1
    assert len(D.TARGET_Q) == 4 * 49 and D.TARGET_Q.min() == 51
    assert D.EARLY_EPS.max() + 1 < D.EARLY_CYCLES  # inefficiency never uses cycle 50
    ev = D.events([10, 20, 30, 40, 25], [0.3, 0.5, 0.7, 0.9, 1.0])
    assert ev.shape == (261, 8) and ev[D.CYC_EVENTS[120], D.EV_I] == pytest.approx(0.7)


def _perturb_future(batch):
    b = {k: np.array(v) for k, v in batch.items()}
    b["q"][:, D.EARLY_CYCLES :] += 0.1
    b["eps"][:, D.EARLY_CYCLES - 1 :] += 0.01
    b["rpt"][:, 2:] -= 0.1
    return b


def test_early_window_has_no_leakage():
    batch = D.stack(_fake_cells())
    pert = _perturb_future(batch)
    np.testing.assert_allclose(F.encoder_features(batch), F.encoder_features(pert))
    enc = F.encoder_features(batch)
    for a, b in zip(B.gru_inputs(batch, enc)[:3], B.gru_inputs(pert, enc)[:3], strict=True):
        np.testing.assert_allclose(a, b)
    qa, _ = B.curve_forecast(batch)
    qb, _ = B.curve_forecast(pert)
    np.testing.assert_allclose(qa, qb)
    xa = B.gbt_rows(batch, enc)[0]
    xb = B.gbt_rows(pert, enc)[0]
    np.testing.assert_allclose(xa, xb)
    np.testing.assert_allclose(F.early_sequence(batch), F.early_sequence(pert))


CASES = [
    ("none", True, "map"),
    ("mlp", True, "map"),
    ("kan", True, "map"),
    ("sparse", True, "map"),
    ("neural", False, "map"),
    ("none", True, "amortized"),
    ("mlp", True, "sequence"),
]


@pytest.mark.parametrize("corr,phys,lat", CASES)
def test_fleet_models_run_and_latents_ignore_future(corr, phys, lat):
    batch = D.stack(_fake_cells())
    batch["enc"] = F.encoder_features(batch)
    fb = {k: batch[k] for k in ("events", "q", "eps", "rpt", "enc")}
    fb["enc_seq"] = F.early_sequence(batch)
    spec = F.Spec(physics=phys, correction=corr, latents=lat)
    params, _ = F.fit_fleet(spec, fb, steps=20, lr=1e-2, sig_eps=1e-4, eval_every=10)
    q, r, z = F.forecast(spec, params, fb, sig_eps=1e-4)
    assert q.shape == (4, D.N_CYCLES) and r.shape == (4, 6) and np.all(np.isfinite(q))
    pb = _perturb_future(batch)
    pert = {k: v for k, v in pb.items() if k in fb}
    pert["enc"] = F.encoder_features(pb)
    pert["enc_seq"] = F.early_sequence(pb)
    _, _, z2 = F.forecast(spec, params, pert, sig_eps=1e-4)
    np.testing.assert_allclose(z, z2, atol=1e-8)


def test_physics_reduces_capacity_and_is_monotone_in_loss():
    spec = F.Spec(physics=True, correction="none")
    g = F.init_globals(spec, 9)
    ev = D.events([25.0] * 5, [0.5] * 5)
    sim = F.simulate(spec, g, np.zeros(spec.n_z), ev)
    L = np.asarray(sim["L"])
    assert np.all(np.diff(L) >= 0) and L[-1] > 0
    _, eps, rpt = F.observe(sim)
    assert np.all(np.diff(np.asarray(rpt)) < 0) and np.all(np.asarray(eps)[:-1] >= 0)
