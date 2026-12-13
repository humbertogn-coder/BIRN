import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "interrogation" / "interrogation_v1.json"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "benchmarks" / "interrogation" / file
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_worlds_and_jobs():
    run = _load("interrogation_run_t", "run.py")
    cfg = run.load_config(CONFIG)
    cal, ev = run.worlds(cfg, "calibration"), run.worlds(cfg, "evaluation")
    assert len(cal) == 60 and len(ev) == 160
    assert not {w["seed"] for w in cal} & {w["seed"] for w in ev}
    assert len(run.jobs(cfg, "calibration")) == 60 * 5 * 4
    assert len(run.jobs(cfg, "evaluation")) == 160 * 5 * (4 + 2)


def test_frozen_designs_are_valid_and_nested():
    run = _load("interrogation_run_t2", "run.py")
    cfg = run.load_config(CONFIG)
    designs = json.loads(run.design_path(cfg).read_text())
    for name in ("constant", "constant_d", "d_optimal", "ds_optimal"):
        seqs = np.asarray(designs["strategies"][name]["sequences"])
        assert seqs.shape == (8, 4) and seqs.min() >= 0 and seqs.max() <= 8
    for name in ("constant", "constant_d"):
        seqs = np.asarray(designs["strategies"][name]["sequences"])
        assert np.all(seqs == seqs[:, :1])
    w = run.worlds(cfg, "evaluation")[0]
    a = run.sequences_for(designs, "random", w, 8)
    np.testing.assert_array_equal(a, run.sequences_for(designs, "random", w, 8))


def test_decision_rules_on_synthetic_comparisons():
    summ = _load("interrogation_summary_t", "interrogation_summary.py")
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 2, 60)
    better = summ.compare(0.7 * base, base, False, 2000, 0)
    assert better["a_advantage"] and not better["b_advantage"]
    small = summ.compare(0.9 * base, base, False, 2000, 0)
    assert not small["a_advantage"]
    p_hi, p_lo = rng.uniform(0.5, 1, 60), rng.uniform(0.2, 0.6, 60)
    assert summ.compare(p_hi, p_lo, True, 2000, 0)["a_advantage"]
    assert summ.compare(p_lo, p_hi, True, 2000, 0)["b_advantage"]
