"""Candidate models for interrogation (JAX), simulated on time-varying protocols.

Textbook hypothesis family
--------------------------
The rate laws of ``aging-physics-v1`` (SEI parabolic growth, plating proportional to
``I_c^alpha (s / S_REF) Q``, electrolyte oxidation proportional to ``E / I_c``) with two
switches, giving four nested hypotheses (``generators.HYPOTHESES``): plating on/off and
crosstalk on/off (a fraction ``phi`` of the oxidation charge consumes cyclable lithium).
Parameters are a flat vector in the order of ``PARAM_NAMES``; parameters of switched-off
mechanisms are ignored. Activation energies are stored as ``Ea / 50 kJ/mol``.

BIRN-Physics (relaxed)
----------------------
The generalized-mass-action network of ``aging-physics-v1``
(:class:`birn.aging.models.BIRNPhysicsModel`) driven cycle by cycle by the protocol. Here it
is used as a *relaxation of the textbook model*: priors centred on the textbook kinetic
orders, so that it starts from the same knowledge and can deviate where the data ask.
It has no crosstalk channel.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from birn.aging.generator import GAS_CONSTANT, S0, S_REF, T_REF
from birn.aging.models import (
    ORDER_BOUND,
    BIRNPhysicsModel,
    _bookkeeping,
    _order_from_raw,
    _raw_from_order,
)
from birn.interrogation.generators import HYPOTHESES, WORLD_PRIOR

jax.config.update("jax_enable_x64", True)

__all__ = [
    "ACTIVE",
    "BIRN_PRIOR",
    "BIRN_VARIANTS",
    "LATENT_SD",
    "PARAM_NAMES",
    "PRIOR_MEAN",
    "PRIOR_SD",
    "birn_describe",
    "birn_orders",
    "birn_prior_residuals",
    "birn_simulate",
    "birn_unflatten",
    "textbook_simulate",
    "world_theta",
]

PARAM_NAMES = (
    "log_ks",
    "Ea_s",
    "log_kp",
    "Ea_p",
    "alpha",
    "log_ko",
    "Ea_o",
    "log_gamma",
    "logit_phi",
)
_PLATING = (2, 3, 4)
_CROSSTALK = (8,)
ACTIVE = {
    name: tuple(
        i
        for i in range(len(PARAM_NAMES))
        if (sw["plating"] or i not in _PLATING) and (sw["crosstalk"] or i not in _CROSSTALK)
    )
    for name, sw in HYPOTHESES.items()
}
LATENT_SD = 0.3  # prior sd of per-cell log multipliers used by inference (truth: 0.2)


def _moments(spec):
    kind, a, b = spec
    return (a, b) if kind == "normal" else (0.5 * (a + b), (b - a) / np.sqrt(12.0))


PRIOR_MEAN = np.array([_moments(WORLD_PRIOR[n])[0] for n in PARAM_NAMES])
PRIOR_SD = np.array([_moments(WORLD_PRIOR[n])[1] for n in PARAM_NAMES])
_EA = 50e3 / GAS_CONSTANT


def world_theta(world: dict) -> np.ndarray:
    return np.array([world["params"][n] for n in PARAM_NAMES])


def _arrhenius(t, ea):
    return jnp.exp(-ea * _EA * (1.0 / t - 1.0 / T_REF))


def textbook_simulate(theta, z, schedules, plating: bool, crosstalk: bool):
    """Capacity and inefficiency, each (B, N). ``theta`` (9,), ``z`` (B, 3) log multipliers,
    ``schedules`` (B, N, 3). ``plating``/``crosstalk`` are static switches."""
    th = theta
    gamma = jnp.exp(th[7])
    phi = jax.nn.sigmoid(th[8])
    n_cells = schedules.shape[0]

    def body(state, cond):
        q, s, e = state
        t, ic, idis = cond[:, 0], cond[:, 1], cond[:, 2]
        dt = 1.0 / ic + 1.0 / idis + 1.0
        c_s = jnp.exp(th[0] + z[:, 0]) * _arrhenius(t, th[1])
        d_sei = jnp.sqrt(s * s + 2.0 * c_s * dt) - s
        if plating:
            d_dead = jnp.exp(th[2] + z[:, 1]) * _arrhenius(t, th[3]) * ic ** th[4] * (s / S_REF) * q
        else:
            d_dead = jnp.zeros_like(q)
        q_ox = jnp.exp(th[5] + z[:, 2]) * _arrhenius(t, th[6]) * e / ic
        if crosstalk:
            d_dead = d_dead + phi * q_ox
        q_d, eps, s_n, _, e_n = _bookkeeping(q, s, 0.0, e, d_sei, d_dead, q_ox, gamma)
        return (q_d, s_n, e_n), (q_d, eps)

    init = (jnp.ones(n_cells), jnp.full(n_cells, S0), jnp.ones(n_cells))
    _, (q, eps) = jax.lax.scan(body, init, jnp.swapaxes(schedules, 0, 1))
    return q.T, eps.T


# ---------------------------------------------------------------- BIRN-Physics (relaxed)
# Kinetic orders: rows sei, plating, oxidation; columns s, Q, E, I_c (the SEI order in s comes
# from ``rho_sei``). Variants:
#   "free":     every order 3 tanh(raw / 3) in (-3, 3), as in aging-physics-v1;
#   "monotone": orders in the reactant amounts Q and E restricted to [0, 3) (a rate cannot grow
#               as its reactants are depleted), others as in "free". Chosen as the primary
#               variant during calibration (D-0041): with free orders, a negative order in
#               the electrolyte made SEI growth diverge as E -> 0 in hot extrapolation.
_TEXTBOOK_ORDERS = BIRNPhysicsModel.true_orders()
_REACTANT_COLUMNS = np.array([False, True, True, False])
_SMOOTH = 0.05  # sharpness of the smooth rectifier used for non-negative orders
_ZERO_RAW = -0.15  # raw value representing a zero order in the monotone variant
ORDER_PRIOR_SD = 0.5
BIRN_VARIANTS = ("monotone", "free")


def birn_orders(raw, variant: str):
    free = _order_from_raw(raw)
    if variant == "free":
        return free
    positive = ORDER_BOUND * jnp.tanh(_SMOOTH * jax.nn.softplus(raw / _SMOOTH) / ORDER_BOUND)
    return jnp.where(jnp.asarray(_REACTANT_COLUMNS)[None, :], positive, free)


def _raw_orders(orders, variant: str):
    raw = np.asarray(_raw_from_order(orders), dtype=float)
    if variant == "monotone":
        o = ORDER_BOUND * np.arctanh(np.asarray(orders) / ORDER_BOUND)
        with np.errstate(over="ignore", divide="ignore"):
            pos = _SMOOTH * np.log(np.expm1(np.maximum(o, 1e-12) / _SMOOTH))
        pos = np.where(o > 0, pos, _ZERO_RAW)
        raw = np.where(_REACTANT_COLUMNS[None, :], pos, raw)
    return raw


def _birn_template(variant: str):
    orders = _TEXTBOOK_ORDERS.copy()
    orders[1, 3] = _moments(WORLD_PRIOR["alpha"])[0]
    return {
        "log_k": jnp.array([PRIOR_MEAN[0], PRIOR_MEAN[2] - np.log(S_REF), PRIOR_MEAN[5]]),
        "Ea": jnp.array([PRIOR_MEAN[1], PRIOR_MEAN[3], PRIOR_MEAN[6]]),
        "orders": jnp.asarray(_raw_orders(orders, variant)),
        "rho_sei": jnp.asarray(np.log(0.5)),  # a = -3 sigmoid(rho) = -1
        "log_gamma": jnp.asarray(PRIOR_MEAN[7]),
    }


_, birn_unflatten = ravel_pytree(_birn_template("free"))


def _birn_prior(variant):
    tree = _birn_template(variant)
    sd = {
        "log_k": jnp.array([PRIOR_SD[0], PRIOR_SD[2], PRIOR_SD[5]]),
        "Ea": jnp.array([PRIOR_SD[1], PRIOR_SD[3], PRIOR_SD[6]]),
        "orders": jnp.full((3, 4), ORDER_PRIOR_SD),
        "rho_sei": jnp.asarray(1.0),
        "log_gamma": jnp.asarray(PRIOR_SD[7]),
    }
    mask = {k: np.ones(np.shape(v)) for k, v in tree.items()}
    mask["orders"][0, 0] = 0.0  # unused: the SEI order in s comes from rho_sei
    return {
        "mean": np.asarray(ravel_pytree(tree)[0]),
        "sd": np.asarray(ravel_pytree(sd)[0]),
        "free": np.asarray(ravel_pytree(mask)[0]) > 0.5,
        "order_mean": birn_orders(tree["orders"], variant),
    }


BIRN_PRIOR = {v: _birn_prior(v) for v in BIRN_VARIANTS}


def birn_prior_residuals(flat, variant: str):
    """Gaussian prior as residuals. Kinetic orders are penalised in order space (sd
    ``ORDER_PRIOR_SD`` around the textbook orders), the SEI order through ``rho_sei``."""
    prior = BIRN_PRIOR[variant]
    tree, mean, sd = (
        birn_unflatten(flat),
        birn_unflatten(prior["mean"]),
        birn_unflatten(prior["sd"]),
    )
    parts = [(tree[k] - mean[k]).ravel() / sd[k].ravel() for k in ("log_k", "Ea")]
    parts += [jnp.atleast_1d((tree[k] - mean[k]) / sd[k]) for k in ("rho_sei", "log_gamma")]
    d_orders = (birn_orders(tree["orders"], variant) - prior["order_mean"]) / ORDER_PRIOR_SD
    parts.append(d_orders.ravel()[1:])  # drop the unused orders[0, 0]
    return jnp.concatenate(parts)


def _birn_step(th, cond, z, state, variant):
    """One cycle of BIRN-Physics (same equations as ``BIRNPhysicsModel.step``)."""
    t, ic, idis = cond[0], cond[1], cond[2]
    q, s, _, e = state
    log_a = th["log_k"] + z - th["Ea"] * _EA * (1.0 / t - 1.0 / T_REF)
    tiny = 1e-9
    logs = jnp.stack(
        [
            jnp.log(jnp.maximum(s, tiny)),
            jnp.log(jnp.maximum(q, tiny)),
            jnp.log(jnp.maximum(e, tiny)),
            jnp.log(ic),
        ]
    )
    orders = birn_orders(th["orders"], variant)
    a = -ORDER_BOUND * jax.nn.sigmoid(th["rho_sei"])
    c_s = jnp.exp(log_a[0] + orders[0, 1:] @ logs[1:])
    s_safe = jnp.maximum(s, tiny)
    hours = 1.0 / ic + 1.0 / idis + 1.0
    s_next = (s_safe ** (1.0 - a) + (1.0 - a) * c_s * hours) ** (1.0 / (1.0 - a))
    d_sei = s_next - s_safe
    d_dead = jnp.exp(log_a[1] + orders[1] @ logs)
    q_ox = jnp.exp(log_a[2] + orders[2] @ logs)
    return d_sei, d_dead, q_ox


def birn_simulate(flat, z, schedules, variant: str = "monotone"):
    """BIRN-Physics on per-cycle protocols: (B, N) capacity and inefficiency."""
    th = birn_unflatten(flat)
    gamma = jnp.exp(th["log_gamma"])

    def one_cell(zc, sched):
        def body(state, cond):
            q, s, d, e = state
            d_sei, d_dead, q_ox = _birn_step(th, cond, zc, state, variant)
            q_d, eps, s_n, d_n, e_n = _bookkeeping(q, s, d, e, d_sei, d_dead, q_ox, gamma)
            return (q_d, s_n, d_n, e_n), (q_d, eps)

        init = (jnp.ones(()), jnp.asarray(S0), jnp.zeros(()), jnp.ones(()))
        return jax.lax.scan(body, init, sched)[1]

    return jax.vmap(one_cell)(z, schedules)


def birn_describe(flat, variant: str) -> dict:
    th = birn_unflatten(jnp.asarray(flat))
    orders = np.asarray(birn_orders(th["orders"], variant)).copy()
    orders[0, 0] = float(-ORDER_BOUND * jax.nn.sigmoid(th["rho_sei"]))
    ea = 50.0 * np.asarray(th["Ea"])
    return {
        "Ea_s": float(ea[0]),
        "Ea_p": float(ea[1]),
        "Ea_o": float(ea[2]),
        "gamma": float(np.exp(th["log_gamma"])),
        "orders": orders.tolist(),
    }
