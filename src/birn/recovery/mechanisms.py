"""Local repair rules added after the unmodified Physarum step.

Every rule is a post-processing of the conductances returned by the original step and is the
identity when its strength is zero, so the original architecture is recovered exactly. Rules
read only surviving states, static parameters and static references; never labels, stored
copies of the episode, or the intact network.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from birn.physarum.adaptation import conductance_step, reinforcement
from birn.physarum.network import D_MIN
from birn.physarum.transport import dynamic_step

__all__ = [
    "budget_rule",
    "capacity",
    "homeostatic_rule",
    "regeneration_step",
    "replace_units",
    "uniform_rescale",
]

EPS = 1e-6


def capacity(b_abs, d):
    """``C_i = sum_j D_ij``."""
    return b_abs.T @ d


def homeostatic_rule(b_abs, c_ref, gamma):
    """R1. Exact flow of ``dD/dt = gamma D (H_i + H_j) / 2`` for ``H`` frozen during the step.

    ``H <= 1`` and turns negative once capacity exceeds its target, so growth is self-limiting.
    """

    def rule(d, d_prev, x):
        h = (c_ref - capacity(b_abs, d)) / (c_ref + EPS)
        return d * jnp.exp(gamma * 0.5 * (b_abs @ h))

    return rule


def budget_rule(b, budget, rho, p, alive_fraction=None):
    """R2. Move a fraction ``rho`` of the conductance towards a flux-proportional allocation.

    ``budget``: total conductance to distribute (fixed), or ``None`` to conserve the current
    total (adaptive). Edges with zero conductance (removed) receive nothing.
    """

    def rule(d, d_prev, x):
        alive = (d > 0).astype(d.dtype)
        r = alive * (jnp.abs(d_prev * (b @ x)) + 1e-3) ** p
        total = jnp.sum(d) if budget is None else budget
        return (1 - rho) * d + rho * total * r / (jnp.sum(r) + 1e-30)

    return rule


def uniform_rescale(d, total_ref):
    """Control: one global factor restores the reference total conductance (nonlocal)."""
    return d * total_ref / (jnp.sum(d) + EPS)


def replace_units(p, s, unit, edges, *, x_init, d_init, key=None, x_mean=None, d_mean=None):
    """R5. State after removed compartments are replaced; survivors are untouched.

    ``unit``: 0 for replaced nodes. ``d_init``: ``small`` | ``static`` (trained initial
    conductance, a static parameter) | ``local`` (mean surviving conductance of the
    surviving neighbour) | ``mean`` (training-set mean: external control).
    ``x_init``: ``zero`` | ``random`` | ``neighbor`` | ``weighted`` | ``equilibrium`` | ``mean``.
    """
    i, j = edges[:, 0], edges[:, 1]
    ea = unit[i] * unit[j]
    d_s, x_s = s["D"] * ea, s["x"] * unit
    n = unit.shape[0]
    cap = jnp.zeros(n).at[i].add(d_s).at[j].add(d_s)
    deg = jnp.zeros(n).at[i].add(ea).at[j].add(ea)
    mean_d = cap / jnp.maximum(deg, 1.0)
    if d_init == "small":
        new = jnp.full_like(d_s, 0.01)
    elif d_init == "static":
        new = D_MIN + jax.nn.softplus(p["d0"])
    elif d_init == "local":
        both = (1 - unit[i]) * (1 - unit[j])
        grand = jnp.sum(d_s) / jnp.maximum(jnp.sum(ea), 1.0)
        new = unit[i] * mean_d[i] + unit[j] * mean_d[j] + both * grand
    elif d_init == "mean":
        new = d_mean
    else:
        raise ValueError(d_init)
    d = d_s + (1 - ea) * new
    # neighbours of a replacement that are themselves alive
    wi, wj = d * unit[j], d * unit[i]
    ui, uj = unit[j], unit[i]
    acc = lambda a, c: jnp.zeros(n).at[i].add(a).at[j].add(c)  # noqa: E731
    if x_init == "zero":
        xn = jnp.zeros(n)
    elif x_init == "random":
        xn = jax.random.normal(key, (n,))
    elif x_init == "neighbor":
        xn = acc(ui * x_s[j], uj * x_s[i]) / jnp.maximum(acc(ui, uj), 1.0)
    elif x_init == "weighted":
        xn = acc(wi * x_s[j], wj * x_s[i]) / (acc(wi, wj) + EPS)
    elif x_init == "equilibrium":
        xn = (p["b_in"] + acc(wi * x_s[j], wj * x_s[i])) / (jax.nn.softplus(p["lam"]) + acc(wi, wj))
    elif x_init == "mean":
        xn = x_mean
    else:
        raise ValueError(x_init)
    return {"x": x_s + (1 - unit) * xn, "D": d}


def regeneration_step(b, p, s, u, *, pool, unit, c_ref, theta, d_new=0.01):
    """R4. One step on all candidate pairs; ``D = 0`` marks a dormant or removed connection.

    ``p`` holds edge parameters for every pair. A dormant pair of ``pool`` between surviving
    nodes becomes active when ``S_ij = |x_i - x_j| / (K + |x_i - x_j|) > theta`` and at least
    one end is below half of its conductance deficit limit (``C_i < 0.9 C_i_ref``).
    ``theta >= 1`` disables regeneration.
    """
    sp = jax.nn.softplus
    b_abs = jnp.abs(b)
    d = s["D"]
    x = dynamic_step(b, d, sp(p["lam"]), s["x"] * unit, (p["w_in"] @ u + p["b_in"]) * unit) * unit
    f = reinforcement("hill", d * (b @ x), sp(p["k"]))
    beta = sp(p["beta"])
    active = d > 0
    d1 = jnp.where(active, conductance_step(d, f, beta * sp(p["dmax"]), beta, D_MIN), 0.0)
    gap = jnp.abs(b @ x)
    score = gap / (sp(p["k"]) + gap)
    alive = (b_abs @ unit) > 1.5
    deficit = (b_abs @ ((capacity(b_abs, d1) < 0.9 * c_ref) * unit)) > 0
    grow = pool & alive & ~active & deficit & (score > theta)
    d1 = jnp.where(grow, d_new, d1)
    return {"x": x, "D": d1}, x
