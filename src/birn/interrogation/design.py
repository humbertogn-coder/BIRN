"""Batch (non-adaptive) experimental designs for interrogation campaigns.

A design is a list of ``B`` level sequences (one per cell, ``generators.SEGMENTS`` levels
each). Strategies:

* ``constant``: a conventional test matrix, each cell at constant temperature and current
  (``CONSTANT_MATRIX``, nested in the budget).
* ``constant_d``: the D-optimal design restricted to constant protocols.
* ``random``: independent uniformly random level sequences, drawn per world (nested).
* ``d_optimal``: pseudo-Bayesian D-optimal design: greedily maximises the prior average of
  ``log det(P0 + sum_c M_c)``, where ``M_c`` is the marginal Fisher information of cell ``c``
  about the 9 global parameters of the encompassing model (plating and crosstalk on) after
  eliminating that cell's latent multipliers (Schur complement with their prior), and
  ``P0`` is the prior precision.
* ``ds_optimal``: the same, maximising information about the discrimination parameters
  ``(log_kp, logit_phi)`` (Ds-optimality: ``-log det`` of their block of the posterior
  covariance), i.e. about the existence and size of plating and crosstalk.

Greedy selection allows repeated protocols; designs are nested (the first ``B`` cells of the
8-cell design). Designs depend only on the prior, not on any world.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from birn.interrogation.generators import (
    LEVELS,
    SEGMENTS,
    WORLD_PRIOR,
    all_level_sequences,
    schedule_from_levels,
)
from birn.interrogation.models import LATENT_SD, PARAM_NAMES, PRIOR_SD, textbook_simulate

__all__ = [
    "CONSTANT_MATRIX",
    "DESIGN_NOISE",
    "DS_PARAMETERS",
    "STRATEGIES",
    "cell_information",
    "greedy_design",
    "prior_draws",
    "random_design",
]

STRATEGIES = ("constant", "constant_d", "random", "d_optimal", "ds_optimal")
# Conventional matrix (index into LEVELS): reference 25 C / 0.65C, then temperature,
# then current. LEVELS = [(10,.3),(10,.65),(10,1),(25,.3),(25,.65),(25,1),(40,.3),(40,.65),(40,1)]
CONSTANT_MATRIX = (4, 7, 1, 5, 8, 3, 2, 6)
DESIGN_NOISE = (3e-3, 1e-4)  # nominal noise used to compute information (before any data)
DS_PARAMETERS = (PARAM_NAMES.index("log_kp"), PARAM_NAMES.index("logit_phi"))


def prior_draws(n: int, seed: int) -> np.ndarray:
    """Parameter vectors drawn from the world prior (encompassing model), shape (n, 9)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, len(PARAM_NAMES)))
    for j, name in enumerate(PARAM_NAMES):
        kind, a, b = WORLD_PRIOR[name]
        out[:, j] = rng.normal(a, b, n) if kind == "normal" else rng.uniform(a, b, n)
    return out


@functools.partial(jax.jit, static_argnums=())
def _info_batch(theta, schedules):
    """Marginal information (9 x 9) of one cell per schedule, schedules (S, N, 3)."""
    sq, se = DESIGN_NOISE

    def outputs(x, sched):
        q, e = textbook_simulate(x[:9], x[9:][None, :], sched[None], True, True)
        return jnp.concatenate([q[0] / sq, e[0] / se])

    x0 = jnp.concatenate([theta, jnp.zeros(3)])

    def one(sched):
        jac = jax.jacfwd(outputs)(x0, sched)
        f = jac.T @ jac
        f_tt, f_tz, f_zz = f[:9, :9], f[:9, 9:], f[9:, 9:] + jnp.eye(3) / LATENT_SD**2
        return f_tt - f_tz @ jnp.linalg.solve(f_zz, f_tz.T)

    return jax.lax.map(one, schedules, batch_size=256)


def cell_information(thetas: np.ndarray, sequences: np.ndarray | None = None) -> np.ndarray:
    """Per-cell marginal information for every candidate sequence and prior draw,
    shape (n_draws, n_sequences, 9, 9)."""
    seqs = all_level_sequences() if sequences is None else np.asarray(sequences)
    sched = jnp.asarray(schedule_from_levels(seqs))
    return np.stack([np.asarray(_info_batch(jnp.asarray(t), sched)) for t in thetas])


def _criterion(a: np.ndarray, kind: str) -> np.ndarray:
    """``a`` (..., 9, 9) posterior precisions -> criterion (larger is better)."""
    if kind == "d":
        return np.linalg.slogdet(a)[1]
    cov = np.linalg.inv(a)
    idx = np.array(DS_PARAMETERS)
    return -np.linalg.slogdet(cov[..., idx[:, None], idx[None, :]])[1]


def greedy_design(info: np.ndarray, kind: str, n_cells: int) -> tuple[list[int], list[float]]:
    """Greedy selection over candidates. ``info`` (D, S, 9, 9); returns candidate indices and
    the prior-averaged criterion after each addition."""
    p0 = np.diag(1.0 / PRIOR_SD**2)
    current = np.broadcast_to(p0, (info.shape[0], 9, 9)).copy()
    chosen, values = [], []
    for _ in range(n_cells):
        crit = _criterion(current[:, None] + info, kind).mean(axis=0)  # (S,)
        best = int(np.argmax(crit))
        chosen.append(best)
        values.append(float(crit[best]))
        current = current + info[:, best]
    return chosen, values


def random_design(seed: int, n_cells: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(LEVELS), (n_cells, SEGMENTS))


def constant_sequences() -> np.ndarray:
    return np.repeat(np.arange(len(LEVELS))[:, None], SEGMENTS, axis=1)
