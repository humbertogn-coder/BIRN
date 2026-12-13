"""Inference for criticism-v1: data preparation, voltage-curve diagnostics, textbook fits
with Laplace evidence, relaxed and extended fits, detection statistics and predictions.

Measurement model (stated assumptions, criticism-v1): discharge capacities and RPT
capacities with Gaussian noise of 2.5 mAh (5e-4 of the nominal 5 Ah), coulombic
inefficiency from high-precision coulometry with noise 1e-5, RPT voltage curves with 1 mV
noise. Noise of capacities and inefficiencies is re-estimated from each campaign's data
(MAD of second differences); diagnostic noise is fixed from calibration.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from scipy.optimize import least_squares

from birn.criticism import reduced as rd

NOMINAL_AH = 5.0
NOISE = {"q": 5e-4, "eps": 1e-5, "rpt": 5e-4, "voltage": 1e-3}
_MAD = 1.4826


# ------------------------------------------------------------------------------ data
def cell_arrays(npz) -> dict:
    """Noise-free observables of one simulated cell (fractions of nominal capacity)."""
    qd = np.asarray(npz["qd"]) / NOMINAL_AH
    qc = np.asarray(npz["qc"]) / NOMINAL_AH
    keep = [n for n in range(qd.size - 1) if n % rd.SEGMENT_CYCLES != rd.SEGMENT_CYCLES - 1]
    eps = np.array([1.0 - qd[n + 1] / qc[n] for n in keep])
    return {
        "q": qd[rd.Q_CYCLES],
        "eps": eps,
        "rpt": np.asarray(npz["rpt_capacity"]) / NOMINAL_AH,
        "rpt_q": np.asarray(npz["rpt_q_grid"]),
        "rpt_v": np.asarray(npz["rpt_voltage"]),
        "levels": np.asarray(npz["levels"]),
        "true_lli": np.asarray(npz["rpt_lli"]) / 100.0,
        "true_lam_ne": np.asarray(npz["rpt_lam_ne"]) / 100.0,
        "true_lam_pe": np.asarray(npz["rpt_lam_pe"]) / 100.0,
    }


def add_noise(cell: dict, rng) -> dict:
    out = dict(cell)
    out["q"] = cell["q"] + rng.normal(0, NOISE["q"], cell["q"].shape)
    out["eps"] = cell["eps"] + rng.normal(0, NOISE["eps"], cell["eps"].shape)
    out["rpt"] = cell["rpt"] + rng.normal(0, NOISE["rpt"], cell["rpt"].shape)
    out["rpt_v"] = cell["rpt_v"] + rng.normal(0, NOISE["voltage"], cell["rpt_v"].shape)
    return out


def estimate_noise(cells) -> dict:
    def mad2(arrs):
        d2 = np.concatenate([np.diff(a, n=2) for a in arrs])
        return float(_MAD * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))

    def segwise(key):
        arrs = []
        for c in cells:
            x = c[key]
            seg = rd.SEGMENT_CYCLES - 1
            arrs += [x[i : i + seg] for i in range(0, x.size, seg)]
        return arrs

    sq = mad2(segwise("q"))
    return {"q": sq, "eps": mad2(segwise("eps")), "rpt": sq}


# -------------------------------------------------------------- voltage diagnostics
class Diagnostics:
    """Degradation-mode analysis of C/20 discharge curves with the electrode OCPs:
    V(Q) = U_p(y0 + Q / C_p) - U_n(x0 - Q / C_n) - r. LLI is the change of the cyclable
    lithium x0 C_n + y0 C_p, LAM the relative change of C_n and C_p, all relative to the
    first RPT of the same cell."""

    def __init__(self, tables: dict):
        self.sto = np.asarray(tables["sto"])
        self.un = np.asarray(tables["negative"])
        self.up = np.asarray(tables["positive"])

    def _model(self, p, q):
        x0, y0, cn, cp, r = p
        x = np.clip(x0 - q / cn, 0.0, 1.0)
        y = np.clip(y0 + q / cp, 0.0, 1.0)
        return np.interp(y, self.sto, self.up) - np.interp(x, self.sto, self.un) - r

    def fit_curve(self, q, v, start):
        res = least_squares(
            lambda p: self._model(p, q) - v,
            start,
            bounds=([0.5, 0.0, 3.0, 3.0, -0.05], [1.0, 0.6, 9.0, 9.0, 0.1]),
            x_scale=[0.01, 0.01, 0.1, 0.1, 0.005],
        )
        return res.x

    def analyse(self, rpt_q, rpt_v):
        start = np.array([0.9, 0.27, 5.8, 5.6, 0.0])
        fits = []
        for q, v in zip(rpt_q, rpt_v, strict=True):
            start = self.fit_curve(q, v, start)
            fits.append(start)
        fits = np.array(fits)
        li = fits[:, 0] * fits[:, 2] + fits[:, 1] * fits[:, 3]
        return {
            "lli": (li[0] - li) / NOMINAL_AH,
            "lam_ne": 1.0 - fits[:, 2] / fits[0, 2],
            "lam_pe": 1.0 - fits[:, 3] / fits[0, 3],
            "fits": fits,
        }


# --------------------------------------------------------------------------- solver
def _solve(residual_fn, x0, args, max_steps):
    solver = optx.LevenbergMarquardt(rtol=1e-9, atol=1e-9)
    sol = optx.least_squares(residual_fn, solver, x0, args=args, max_steps=max_steps, throw=False)
    r = residual_fn(sol.value, args)
    return sol.value, 0.5 * jnp.sum(r * r), sol.result == optx.RESULTS.successful


MODEL_KINDS = ("textbook", "relaxed", *(f"ext_{e}" for e in rd.EXTENSIONS))


def _relax_orders(extra):
    a = -3.0 * jax.nn.sigmoid(extra[0])
    c = jax.nn.softplus(extra[2] / 0.05) * 0.05
    d = 3.0 * jnp.tanh(extra[6] / 3.0)
    return jnp.stack([a, extra[1], c, extra[3], extra[4], extra[5], d])


@functools.cache
def _program(kind: str, n_cells: int, diag: bool, max_steps: int):
    mean, sd = rd.prior_arrays()
    p = mean.size
    mean_j, sd_j = jnp.asarray(mean), jnp.asarray(sd)
    n_extra = len(rd.RELAX_NAMES) if kind == "relaxed" else (1 if kind.startswith("ext_") else 0)
    ext_on = None
    if kind.startswith("ext_"):
        j = rd.EXTENSIONS.index(kind[4:])
        ext_on = tuple(i == j for i in range(len(rd.EXTENSIONS)))

    def unpack(x):
        return x[:p], x[p : p + n_extra], x[p + n_extra :].reshape(n_cells, rd.N_LATENT)

    def predict(x, events):
        theta, extra, z = unpack(x)
        kw = {}
        if kind == "relaxed":
            kw["relax"] = _relax_orders(extra)
        elif ext_on is not None:
            kw["ext"] = jnp.zeros(len(rd.EXTENSIONS)).at[ext_on.index(True)].set(extra[0])
            kw["ext_on"] = ext_on
        return theta, rd.simulate(theta, z, events, **kw)

    def extra_prior(extra):
        if kind == "relaxed":
            return (_relax_orders(extra) - jnp.asarray(rd.RELAX_MEAN)) / jnp.asarray(rd.RELAX_SD)
        if ext_on is not None:
            return extra / rd.EXT_SD[kind[4:]]
        return jnp.zeros(0)

    def residual_fn(x, args):
        events, data, scales = args
        theta, sim = predict(x, events)
        obs = rd.observables(sim, theta, diag)
        parts = [((o - d) / s).ravel() for o, d, s in zip(obs, data, scales, strict=True)]
        prior = [
            (x[:p] - mean_j) / sd_j,
            extra_prior(x[p : p + n_extra]),
            x[p + n_extra :] / rd.LATENT_SD,
        ]
        return jnp.concatenate(parts + prior)

    def run(starts, args):
        values, costs, ok = jax.vmap(lambda x0: _solve(residual_fn, x0, args, max_steps))(starts)
        costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
        best = jnp.argmin(costs)
        x = values[best]
        jac = jax.jacfwd(residual_fn)(x, args)
        sign, logdet = jnp.linalg.slogdet(jac.T @ jac)
        return {
            "x": x,
            "cost": costs[best],
            "costs": costs,
            "ok": ok,
            "logdet": jnp.where(sign > 0, logdet, jnp.inf),
            "resid": residual_fn(x, args),
        }

    def fade(x, events):
        """Lithium loss of a typical cell (latents zero) on target events."""
        xx = x.at[p + n_extra :].set(0.0)
        theta, extra, _ = unpack(xx)
        z = jnp.zeros((events.shape[0], rd.N_LATENT))
        kw = {}
        if kind == "relaxed":
            kw["relax"] = _relax_orders(extra)
        elif ext_on is not None:
            kw["ext"] = jnp.zeros(len(rd.EXTENSIONS)).at[ext_on.index(True)].set(extra[0])
            kw["ext_on"] = ext_on
        sim = rd.simulate(theta, z, events, **kw)
        return sim["q"] - theta[4]  # capacity change relative to fresh (25 C reference)

    meta = {"p": p, "n_extra": n_extra}
    return jax.jit(run), jax.jit(fade), meta


def _starts(meta, n_cells, kind, n_starts, rng):
    mean, sd = rd.prior_arrays()
    p, ne = meta["p"], meta["n_extra"]
    starts = np.zeros((n_starts, p + ne + rd.N_LATENT * n_cells))
    starts[:, :p] = mean
    starts[1:, :p] += 0.5 * rng.normal(size=(n_starts - 1, p)) * sd
    if kind == "relaxed":
        starts[:, p : p + ne] = [np.log(0.5), 0.0, -0.15, np.log(1e-8), 0.0, 0.0, -1.0]
        starts[1:, p + 3] += rng.normal(size=n_starts - 1) * 2.0
        starts[1:, p + 4] += rng.normal(size=n_starts - 1) * 0.8
    return starts


def fit(kind, events, data, scales, *, diag, n_starts, seed, max_steps=300):
    n_cells = events.shape[0]
    run, fade, meta = _program(kind, n_cells, diag, max_steps)
    rng = np.random.default_rng(seed)
    starts = _starts(meta, n_cells, kind, n_starts, rng)
    args = (
        jnp.asarray(events),
        tuple(jnp.asarray(d) for d in data),
        tuple(float(s) for s in scales),
    )
    out = run(jnp.asarray(starts), args)
    _, sd = rd.prior_arrays()
    log_sd = float(np.sum(np.log(sd))) + rd.N_LATENT * n_cells * float(np.log(rd.LATENT_SD))
    cost = float(out["cost"])
    return {
        "kind": kind,
        "x": np.asarray(out["x"]),
        "cost": cost,
        "costs": np.asarray(out["costs"]),
        "converged": int(np.sum(np.asarray(out["ok"]))),
        "log_evidence": -cost - log_sd - 0.5 * float(out["logdet"]),
        "resid": np.asarray(out["resid"]),
        "meta": meta,
        "fade": fade,
    }


def data_vectors(cells, diag: bool, diagnostics: Diagnostics | None):
    data = [
        np.stack([c["q"] for c in cells]),
        np.stack([c["eps"] for c in cells]),
        np.stack([c["rpt"] for c in cells]),
    ]
    if diag:
        d = [diagnostics.analyse(c["rpt_q"], c["rpt_v"]) for c in cells]
        data += [
            np.stack([x["lli"] for x in d]),
            np.stack([x["lam_ne"] for x in d]),
            np.stack([x["lam_pe"] for x in d]),
        ]
    return data


def block_misfit(resid_data: np.ndarray, block: int = 10) -> float:
    """Block-mean chi-square of the standardised capacity residuals (B, N)."""
    b, n = resid_data.shape
    nb = n // block
    means = resid_data[:, : nb * block].reshape(b, nb, block).mean(axis=2) * np.sqrt(block)
    return float((np.sum(means**2) - means.size) / np.sqrt(2.0 * means.size))
