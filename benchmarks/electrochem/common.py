"""Candidate models, data access and shared scoring of electrochem-v1."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn.electrochem import data as D  # noqa: E402
from birn.electrochem import voltage as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/electrochem/data"
ART = ROOT / "artifacts/electrochem/electrochem-v1"
CFG = json.loads((ROOT / "configs/electrochem/electrochem_v1.json").read_text())
Z = V.Spec
BCS = ("B", "C", "S")

# exact pilot models, penalty 1e-5 (never tuned)
PILOT = {
    "linear_time": Z(),
    "B_fixed": Z("basic", ("B",)),
    "C_fixed": Z("basic", ("C",)),
    "S_fixed": Z("basic", ("S",), implicit=True),
    "E0": Z("e0", kinetics="fixed"),
    "E0_no_losses": Z("e0"),
    "H_fixed": Z("e0", BCS, kinetics="fixed", implicit=True),
}
REACTOR = {
    "P4_fixed": Z("basic", ("P4",)),
    "P8_fixed": Z("basic", ("P8",)),
    "P16_fixed": Z("basic", ("P16",)),
    "B_learned": Z("basic", ("B",), True),
    "C_learned": Z("basic", ("C",), True),
    "S_learned": Z("basic", ("S",), True),
    "P8_learned": Z("basic", ("P8",), True),
    "BIRN_BCS": Z("basic", BCS, True),
    "BIRN_BCS_inventory": Z("basic", BCS, True, inventory=True),
    "E0_tuned": Z("e0", kinetics="fixed"),
    "E0_kinetics": Z("e0", kinetics="learned"),
    "E1_inventory": Z("e0", kinetics="learned", inventory=True),
    "E2_depletion": Z("e0", kinetics="learned", inventory=True, depletion=True),
    "H_learned": Z("e0", BCS, True, "learned"),
    "H1_inventory": Z("e0", BCS, True, "learned", True),
    # amendment A2: reactor counterparts of spline_cross
    "BIRN_cross": Z("basic", BCS, True, cross=True),
    "BIRN_cross_inventory": Z("basic", BCS, True, inventory=True, cross=True),
}
NONREACTOR = {
    "linear_tuned": Z(),
    "spline": Z("spline", knots=8),
    "spline_cross": Z("spline", knots=8, cross=True),
    "E0_matched9": Z("e0", kinetics="fixed", knots=9),
    "E0_matched18": Z("e0", kinetics="fixed", knots=18),
}
# control for H1 only: it contains the inventory reactor, so it is not a nonreactor comparator
CONTROL = {"E1_matched16_scaled": Z("e0", kinetics="learned", inventory=True, knots=16)}
TUNED = REACTOR | NONREACTOR | CONTROL
NEURAL = {f"{k}{h}": (k, h) for k, h in CFG["neural"]["nets"]}


def batches(*splits):
    """One padded batch per split; the test split must be requested by name."""
    cells = D.load_cells(DATA)
    return [D.make_batch(D.load_discharge(DATA, (s,)), cells, length=130) for s in splits]


def bootstrap(a, b, n=None, seed=0):
    """Paired difference of cell errors, cells resampled. Returns mean and 95 % interval."""
    d = np.asarray(a) - np.asarray(b)
    i = np.random.default_rng(seed).integers(0, len(d), (n or CFG["bootstrap"], len(d)))
    return float(d.mean()), np.percentile(d[i].mean(1), [2.5, 97.5]).tolist()
