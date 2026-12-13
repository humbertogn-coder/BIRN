import numpy as np
import pytest

from birn.interrogation import generators as g
from birn.interrogation import inference as inf


def test_noise_estimate_from_second_differences():
    w = g.sample_world("known", 3, "base")
    sched = g.schedule_from_levels(np.random.default_rng(0).integers(0, 9, (8, g.SEGMENTS)))
    out = g.simulate(w, sched, g.cell_multipliers(3, 8))
    rng = np.random.default_rng(1)
    for sq, se in ((1e-3, 1e-5), (3e-3, 1e-4), (1e-2, 1e-3)):
        q = out["Q"] + rng.normal(0, sq, out["Q"].shape)
        e = out["eps"] + rng.normal(0, se, out["eps"].shape)
        hq, he = inf.estimate_noise(q, e)
        assert abs(hq / sq - 1) < 0.1 and abs(he / se - 1) < 0.1


def test_misfit_statistic_null_and_alternative():
    rng = np.random.default_rng(0)
    null = [inf.misfit_statistic(rng.normal(size=(4, 2, 200))) for _ in range(300)]
    assert abs(np.mean(null)) < 0.25 and 0.8 < np.std(null) < 1.2
    drift = rng.normal(size=(4, 2, 200)) + 0.3
    assert inf.misfit_statistic(drift) > 5


def test_posterior_probabilities():
    p = inf.posterior_probabilities({"a": -10.0, "b": -10.0 - np.log(3.0)})
    assert abs(sum(p.values()) - 1) < 1e-12 and abs(p["a"] - 0.75) < 1e-12


@pytest.mark.slow
def test_textbook_fit_recovers_truth_and_hypothesis():
    w = g.sample_world("known", 8, "no_plating")
    seqs = np.array([[8, 6, 2, 0], [0, 2, 6, 8], [7, 7, 1, 1], [4, 4, 4, 4]])
    sched = g.schedule_from_levels(seqs)
    out = g.simulate(w, sched, g.cell_multipliers(8, 4))
    rng = np.random.default_rng(2)
    q = out["Q"] + rng.normal(0, 1e-3, out["Q"].shape)
    e = out["eps"] + rng.normal(0, 1e-5, out["eps"].shape)
    noise = inf.estimate_noise(q, e)
    fits = {h: inf.fit_textbook(h, sched, q, e, noise, n_starts=2, seed=0) for h in g.HYPOTHESES}
    post = inf.posterior_probabilities({h: f["log_evidence"] for h, f in fits.items()})
    assert post["no_plating"] > 0.9
    best = fits["no_plating"]
    for name in ("Ea_s", "Ea_o"):
        j = list(best["active"]).index(
            [
                "log_ks",
                "Ea_s",
                "log_kp",
                "Ea_p",
                "alpha",
                "log_ko",
                "Ea_o",
                "log_gamma",
                "logit_phi",
            ].index(name)
        )
        assert abs(best["theta"][best["active"][j]] - w["params"][name]) < 4 * best["se"][j]
