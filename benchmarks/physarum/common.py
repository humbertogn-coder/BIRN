"""Models, tasks and data streams shared by the physarum-v1 scripts."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import numpy as np

from birn.physarum import network as N
from birn.physarum import tasks as T
from birn.physarum import training as R
from birn.physarum import transport as X
from birn.topology import complete, ring

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/physarum/physarum-v1"
ART.mkdir(parents=True, exist_ok=True)
TASKS = ("assoc", "switch")
N_IN = {"assoc": 11, "switch": 7}
LRS = (3e-3, 1e-2, 3e-2)
DEV_STEPS, STEPS, BATCH, N_STREAM = 1500, 2000, 64, 500
K10 = complete(10)


def _p(**kw):
    return lambda n_in: N.physarum(n_in, 10, K10, **kw)


MODELS = {
    # Physarum family on the complete graph with 10 nodes: 45 edges, 55 dynamic states
    "P2_x": _p(),
    "P2_xD": _p(readout="xD"),
    "P1_reservoir": _p(readout="xD", train_internal=False),
    "P0_fixed": _p(adapt=False),
    "P0_extra_states": _p(readout="xD", couple=False),
    "P2_hebb": _p(law="hebb"),
    "P2_hebb_xD": _p(law="hebb", readout="xD"),
    "P2_linear": _p(law="linear"),
    "P2_single_rate": _p(single_rate=True),
    "P2_small_world": lambda n_in: N.physarum(n_in, 18, X.small_world(18, 4, 0.2, 0)),
    # conventional controls
    "gru_params": lambda n_in: N.gru(n_in, 7),
    "gru_states": lambda n_in: N.gru(n_in, 55),
    "hebbian": lambda n_in: N.hebbian(n_in, 7),
    "fast_weights": lambda n_in: N.fast_weights(n_in, 7),
    "fwp": lambda n_in: N.fwp(n_in, 7, 8),
}
TOPOLOGIES = {
    "ring_28": lambda n_in: N.physarum(n_in, 28, ring(28), readout="xD"),
    "small_world_18": lambda n_in: N.physarum(n_in, 18, X.small_world(18, 4, 0.2, 0), readout="xD"),
    "random_14": lambda n_in: N.physarum(n_in, 14, X.sparse_random(14, 41, 0), readout="xD"),
    "complete_10": MODELS["P2_xD"],
}
TUNED = tuple(MODELS)
TRAIN_KEYS, TEST_KEYS = T.key_pools()


def make(name, task):
    return (MODELS | TOPOLOGIES)[name](N_IN[task])


def batch(task, rng, size, *, delay=None, pool=None):
    if task == "assoc":
        pool = TRAIN_KEYS if pool is None else pool
        if delay is None:
            delay = int(rng.integers(0, 21))
            return T.association(rng, pool, size, delay=delay, pad=20 - delay)
        return T.association(rng, pool, size, delay=delay)
    u, y, *_ = T.switching(rng, size)
    return u, y


def train(task, name, *, seed, lr, steps):
    """Data streams depend only on (task, seed): every model sees the same batches."""
    rng = np.random.default_rng([seed, TASKS.index(task), 1])
    stream = [batch(task, rng, BATCH) for _ in range(N_STREAM)]
    val_rng = np.random.default_rng([seed, TASKS.index(task), 2])
    parts = [batch(task, val_rng, 64) for _ in range(8)]
    val = tuple(np.concatenate(a) for a in zip(*parts, strict=True))
    return R.fit(
        make(name, task),
        lambda i: stream[i % N_STREAM],
        val,
        seed=seed,
        lr=lr,
        steps=steps,
        n_in=N_IN[task],
    )
