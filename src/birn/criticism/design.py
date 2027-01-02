"""Batch designs for criticism-v1.

* ``conventional``: constant protocols (nested matrix 25/0.65, 40/0.65, 10/0.65, 25/1.0).
* ``d_optimal``: pseudo-Bayesian D-optimal for the textbook parameters.
* ``criticism``: maximises the prior-averaged sum over the extension library (E0, E1, E2,
  E3, E5) of the log information about each extension amplitude, with the textbook
  parameters and the cell latents as nuisance parameters - the local power of a test for
  each generic missing mechanism.

Information uses the capacity, inefficiency and RPT-capacity observables at nominal noise.
Per-cell information is the Schur complement after eliminating that cell's latent with its
prior; designs are greedy (repeats allowed), hence nested in the budget.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from birn.criticism import reduced as rd

NOMINAL = (5e-4, 1e-5, 5e-4)
CRITICISM_TERMS = ("E0", "E1", "E2", "E3", "E5")
N_THETA = len(rd.PARAM_NAMES)
N_EXT = len(rd.EXTENSIONS)


def all_sequences() -> np.ndarray:
    return np.array(list(itertools.product(range(len(rd.LEVELS)), repeat=rd.SEGMENTS)))


def prior_draws(n: int, seed: int) -> np.ndarray:
    mean, sd = rd.prior_arrays()
    rng = np.random.default_rng(seed)
    return mean + sd * rng.normal(size=(n, mean.size))


@jax.jit
def _info_batch(theta, events):
    """Per-cell information on (theta, extension amplitudes), (S, 16, 16)."""
    on = tuple(True for _ in rd.EXTENSIONS)

    def outputs(x, ev):
        th, z, amp = x[:N_THETA], x[N_THETA : N_THETA + 1], x[N_THETA + 1 :]
        sim = rd.simulate(th, z[None, :], ev[None], ext=amp, ext_on=on)
        q, eps, rpt = rd.observables(sim, th, False)
        return jnp.concatenate([q[0] / NOMINAL[0], eps[0] / NOMINAL[1], rpt[0] / NOMINAL[2]])

    x0 = jnp.concatenate([theta, jnp.zeros(1), jnp.zeros(N_EXT)])
    keep = np.r_[0:N_THETA, N_THETA + 1 : N_THETA + 1 + N_EXT]

    def one(ev):
        jac = jax.jacfwd(outputs)(x0, ev)
        f = jac.T @ jac
        f_kk = f[keep][:, keep]
        f_kz = f[keep][:, N_THETA : N_THETA + 1]
        f_zz = f[N_THETA, N_THETA] + 1.0 / rd.LATENT_SD**2
        return f_kk - f_kz @ f_kz.T / f_zz

    return jax.lax.map(one, events, batch_size=128)


def cell_information(thetas, sequences) -> np.ndarray:
    events = jnp.asarray(np.stack([rd.events_for_levels(s) for s in sequences]))
    return np.stack([np.asarray(_info_batch(jnp.asarray(t), events)) for t in thetas])


def prior_precision() -> np.ndarray:
    _, sd = rd.prior_arrays()
    ext_sd = np.array([rd.EXT_SD[e] for e in rd.EXTENSIONS])
    return np.diag(1.0 / np.r_[sd, ext_sd] ** 2)


def criterion(a: np.ndarray, kind: str) -> np.ndarray:
    """``a`` (..., 16, 16) posterior precisions -> criterion (larger is better)."""
    th = np.arange(N_THETA)
    if kind == "d":
        return np.linalg.slogdet(a[..., th[:, None], th[None, :]])[1]
    total = 0.0
    a_tt_inv = np.linalg.inv(a[..., th[:, None], th[None, :]])
    for name in CRITICISM_TERMS:
        j = N_THETA + rd.EXTENSIONS.index(name)
        a_jt = a[..., j, :N_THETA]
        schur = a[..., j, j] - np.einsum("...i,...ij,...j->...", a_jt, a_tt_inv, a_jt)
        total = total + np.log(schur * rd.EXT_SD[name] ** 2)
    return total


def greedy(info: np.ndarray, kind: str, n_cells: int):
    p0 = prior_precision()
    current = np.broadcast_to(p0, (info.shape[0], *p0.shape)).copy()
    chosen, values = [], []
    for _ in range(n_cells):
        crit = criterion(current[:, None] + info, kind).mean(axis=0)
        best = int(np.argmax(crit))
        chosen.append(best)
        values.append(float(crit[best]))
        current = current + info[:, best]
    return chosen, values


def design_value(info_subset: np.ndarray, kind: str) -> float:
    """Criterion of a fixed design given its per-cell information (D, B, 16, 16)."""
    a = prior_precision() + info_subset.sum(axis=1)
    return float(criterion(a, kind).mean())
