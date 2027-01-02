"""Inference for interrogation campaigns: noise estimated from the data, MAP by
Levenberg-Marquardt, Laplace evidence, marginal uncertainty and a misfit test.

Every term of the negative log posterior is written as a residual, so the problem is a
nonlinear least-squares problem: data residuals scaled by the *estimated* noise (this fixes
the fixed-loss-scale flaw found in ``aging-physics-v1``), Gaussian prior residuals for the
global parameters and per-cell latent residuals ``z / LATENT_SD``. The Gauss-Newton matrix
``J^T J`` of that residual vector is the Laplace precision.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from birn.interrogation.generators import HYPOTHESES
from birn.interrogation.models import (
    ACTIVE,
    BIRN_PRIOR,
    LATENT_SD,
    PRIOR_MEAN,
    PRIOR_SD,
    birn_prior_residuals,
    birn_simulate,
    textbook_simulate,
)

__all__ = [
    "BLOCK",
    "estimate_noise",
    "fit_birn",
    "fit_textbook",
    "misfit_statistic",
    "posterior_probabilities",
]

BLOCK = 10  # cycles per block in the misfit statistic
_MAD = 1.4826


def estimate_noise(q_obs: np.ndarray, eps_obs: np.ndarray) -> tuple[float, float]:
    """Noise standard deviations of capacity and inefficiency from the data alone: robust
    (MAD) scale of second differences, pooled over cells, divided by sqrt(6)."""

    def one(y):
        d2 = np.diff(np.asarray(y), n=2, axis=1).ravel()
        return float(_MAD * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))

    return one(q_obs), one(eps_obs)


def misfit_statistic(resid: np.ndarray, block: int = BLOCK) -> float:
    """Block-mean chi-square of standardised data residuals ``(B, 2, N)``: under a correct
    model each block mean times sqrt(block) is approximately N(0, 1);
    ``T = (sum b^2 - n_b) / sqrt(2 n_b)``. Large ``T`` = systematic misfit."""
    b, k, n = resid.shape
    nb = n // block
    means = resid[:, :, : nb * block].reshape(b, k, nb, block).mean(axis=3) * np.sqrt(block)
    m = means.size
    return float((np.sum(means**2) - m) / np.sqrt(2.0 * m))


def posterior_probabilities(log_evidence: dict) -> dict:
    names = list(log_evidence)
    v = np.array([log_evidence[n] for n in names])
    p = np.exp(v - v.max())
    p /= p.sum()
    return dict(zip(names, p.tolist(), strict=True))


# ------------------------------------------------------------------------------ solver
def _solve(residual_fn, x0, args, max_steps):
    solver = optx.LevenbergMarquardt(rtol=1e-9, atol=1e-9)
    sol = optx.least_squares(residual_fn, solver, x0, args=args, max_steps=max_steps, throw=False)
    r = residual_fn(sol.value, args)
    return (
        sol.value,
        0.5 * jnp.sum(r * r),
        sol.stats["num_steps"],
        sol.result == optx.RESULTS.successful,
    )


def _laplace(residual_fn, x, args):
    jac = jax.jacfwd(residual_fn)(x, args)
    h = jac.T @ jac
    sign, logdet = jnp.linalg.slogdet(h)
    return h, jnp.where(sign > 0, logdet, jnp.inf)


# ---------------------------------------------------------------------------- textbook
@functools.cache
def _textbook_program(hypothesis: str, n_cells: int, n_cycles: int, max_steps: int):
    sw = HYPOTHESES[hypothesis]
    active = np.array(ACTIVE[hypothesis])
    p = active.size
    mean = jnp.asarray(PRIOR_MEAN)
    sd_a = jnp.asarray(PRIOR_SD[active])

    def unpack(x):
        theta = mean.at[active].set(x[:p])
        return theta, x[p:].reshape(n_cells, 3)

    def residual_fn(x, args):
        sched, q_obs, e_obs, sq, se = args
        theta, z = unpack(x)
        q, e = textbook_simulate(theta, z, sched, sw["plating"], sw["crosstalk"])
        data = jnp.concatenate([((q - q_obs) / sq).ravel(), ((e - e_obs) / se).ravel()])
        prior = jnp.concatenate([(x[:p] - mean[active]) / sd_a, x[p:] / LATENT_SD])
        return jnp.concatenate([data, prior])

    def run(starts, args):
        values, costs, steps, ok = jax.vmap(lambda x0: _solve(residual_fn, x0, args, max_steps))(
            starts
        )
        costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
        best = jnp.argmin(costs)
        x = values[best]
        h, logdet = _laplace(residual_fn, x, args)
        r = residual_fn(x, args)
        theta, z = unpack(x)
        return {
            "x": x,
            "theta": theta,
            "z": z,
            "cost": costs[best],
            "costs": costs,
            "steps": steps,
            "ok": ok,
            "h": h,
            "logdet": logdet,
            "resid": r,
        }

    def predict(theta, sched):
        return textbook_simulate(
            theta, jnp.zeros((sched.shape[0], 3)), sched, sw["plating"], sw["crosstalk"]
        )

    return jax.jit(run), jax.jit(predict), active


def fit_textbook(
    hypothesis: str,
    schedules,
    q_obs,
    eps_obs,
    noise,
    *,
    n_starts: int,
    seed: int,
    max_steps: int = 400,
    targets=None,
) -> dict:
    """MAP + Laplace for one hypothesis. Starts: the prior mean and ``n_starts - 1`` draws
    from the Gaussian prior (latents at zero)."""
    b, n = q_obs.shape
    run, predict, active = _textbook_program(hypothesis, b, n, max_steps)
    rng = np.random.default_rng(seed)
    p = active.size
    starts = np.zeros((n_starts, p + 3 * b))
    starts[:, :p] = PRIOR_MEAN[active]
    starts[1:, :p] += rng.normal(0.0, 1.0, (n_starts - 1, p)) * PRIOR_SD[active]
    args = (
        jnp.asarray(schedules),
        jnp.asarray(q_obs),
        jnp.asarray(eps_obs),
        float(noise[0]),
        float(noise[1]),
    )
    out = run(jnp.asarray(starts), args)
    cost, logdet = float(out["cost"]), float(out["logdet"])
    log_sd = float(np.sum(np.log(PRIOR_SD[active]))) + 3 * b * float(np.log(LATENT_SD))
    cov = np.linalg.pinv(np.asarray(out["h"]))
    resid = np.asarray(out["resid"])[: 2 * b * n].reshape(2, b, n).transpose(1, 0, 2)
    result = {
        "hypothesis": hypothesis,
        "theta": np.asarray(out["theta"]),
        "z": np.asarray(out["z"]),
        "se": np.sqrt(np.clip(np.diag(cov)[:p], 0, None)),
        "active": active,
        "cost": cost,
        "start_costs": np.asarray(out["costs"]),
        "steps": np.asarray(out["steps"]),
        "converged": np.asarray(out["ok"]),
        "log_evidence": -cost - log_sd - 0.5 * logdet,
        "misfit": misfit_statistic(resid),
        "rss_per_obs": float(np.mean(resid**2)),
    }
    if targets is not None:
        result["target_q"] = np.asarray(predict(out["theta"], jnp.asarray(targets))[0])
    return result


# ------------------------------------------------------------------------ BIRN-Physics
@functools.cache
def _birn_program(variant: str, n_cells: int, n_cycles: int, max_steps: int):
    prior = BIRN_PRIOR[variant]
    mean = jnp.asarray(prior["mean"])
    free = np.flatnonzero(prior["free"])
    p = free.size

    def unpack(x):
        return mean.at[free].set(x[:p]), x[p:].reshape(n_cells, 3)

    def residual_fn(x, args):
        sched, q_obs, e_obs, sq, se = args
        flat, z = unpack(x)
        q, e = birn_simulate(flat, z, sched, variant)
        data = jnp.concatenate([((q - q_obs) / sq).ravel(), ((e - e_obs) / se).ravel()])
        return jnp.concatenate([data, birn_prior_residuals(flat, variant), x[p:] / LATENT_SD])

    def run(starts, args):
        values, costs, steps, ok = jax.vmap(lambda x0: _solve(residual_fn, x0, args, max_steps))(
            starts
        )
        costs = jnp.where(jnp.isfinite(costs), costs, jnp.inf)
        best = jnp.argmin(costs)
        flat, z = unpack(values[best])
        r = residual_fn(values[best], args)
        return {
            "flat": flat,
            "z": z,
            "cost": costs[best],
            "costs": costs,
            "steps": steps,
            "ok": ok,
            "resid": r,
        }

    def predict(flat, sched):
        return birn_simulate(flat, jnp.zeros((sched.shape[0], 3)), sched, variant)

    return jax.jit(run), jax.jit(predict), free


def fit_birn(
    schedules,
    q_obs,
    eps_obs,
    noise,
    *,
    n_starts: int,
    seed: int,
    variant: str = "monotone",
    max_steps: int = 600,
    targets=None,
) -> dict:
    """MAP of BIRN-Physics (relaxed prior). Starts: the prior mean and ``n_starts - 1``
    perturbations of half a prior standard deviation (latents at zero)."""
    b, n = q_obs.shape
    run, predict, free = _birn_program(variant, b, n, max_steps)
    prior = BIRN_PRIOR[variant]
    rng = np.random.default_rng(seed)
    p = free.size
    starts = np.zeros((n_starts, p + 3 * b))
    starts[:, :p] = prior["mean"][free]
    starts[1:, :p] += 0.5 * rng.normal(0.0, 1.0, (n_starts - 1, p)) * prior["sd"][free]
    args = (
        jnp.asarray(schedules),
        jnp.asarray(q_obs),
        jnp.asarray(eps_obs),
        float(noise[0]),
        float(noise[1]),
    )
    out = run(jnp.asarray(starts), args)
    resid = np.asarray(out["resid"])[: 2 * b * n].reshape(2, b, n).transpose(1, 0, 2)
    result = {
        "flat": np.asarray(out["flat"]),
        "z": np.asarray(out["z"]),
        "cost": float(out["cost"]),
        "start_costs": np.asarray(out["costs"]),
        "steps": np.asarray(out["steps"]),
        "converged": np.asarray(out["ok"]),
        "misfit": misfit_statistic(resid),
        "variant": variant,
    }
    if targets is not None:
        result["target_q"] = np.asarray(predict(out["flat"], jnp.asarray(targets))[0])
    return result
