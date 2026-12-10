"""Algebraic flowsheet units and the exact mixed-tank update.

Two semantics are kept apart (specification §4.1):

* *signal* units act on dimensionless features (``mix_signals``, ``cstr_step``, ``cstr_bank``,
  ``second_order_batch``);
* *physical* units do bookkeeping on volumetric flows and molar fluxes (``mix_streams``,
  ``split_stream``, ``separate_species``) and conserve every species exactly.

Structural arguments (fractions, flows used as static configuration) are validated eagerly
with NumPy when they are concrete; traced values are not validated.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "bounded_time_constant",
    "cstr_bank",
    "cstr_step",
    "mix_signals",
    "mix_streams",
    "second_order_batch",
    "separate_species",
    "split_stream",
]

_SUM_ATOL = 1e-12


def _concrete(value) -> np.ndarray | None:
    """NumPy view of ``value`` if it is concrete, ``None`` if it is a JAX tracer."""
    if isinstance(value, jax.core.Tracer):
        return None
    return np.asarray(value)


def _check_fractions(name: str, value, axis: int) -> None:
    concrete = _concrete(value)
    if concrete is None:
        return
    if not np.all(np.isfinite(concrete)) or np.any(concrete < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative")
    if not np.allclose(concrete.sum(axis=axis), 1.0, rtol=0.0, atol=_SUM_ATOL):
        raise ValueError(f"{name} must sum to 1 along axis {axis}")


# ------------------------------------------------------------------------------ signal mode
def mix_signals(logits: jax.Array, signals: jax.Array) -> jax.Array:
    """Convex combination ``sum_j softmax(logits)_j * signals[j]`` (signal-mode mixer).

    ``signals`` has shape ``(J, ...)`` and ``logits`` shape ``(J,)``. This is a convex
    combination, not a general signed affine layer, and it claims no mass conservation.
    """
    logits = jnp.asarray(logits)
    signals = jnp.asarray(signals)
    if logits.ndim != 1 or signals.shape[0] != logits.shape[0]:
        raise ValueError("logits must have shape (J,) and signals shape (J, ...)")
    weights = jax.nn.softmax(logits)
    return jnp.tensordot(weights, signals, axes=1)


def bounded_time_constant(raw: jax.Array, tau_min: float, tau_max: float) -> jax.Array:
    """``tau = tau_min + (tau_max - tau_min) * sigmoid(raw)``, with ``0 < tau_min < tau_max``."""
    if not (0.0 < tau_min < tau_max) or not np.isfinite(tau_max):
        raise ValueError("require 0 < tau_min < tau_max < inf")
    return tau_min + (tau_max - tau_min) * jax.nn.sigmoid(jnp.asarray(raw))


def cstr_step(state: jax.Array, inlet: jax.Array, dt: jax.Array, rate: jax.Array) -> jax.Array:
    """Exact update of an inert mixed tank, ``dm/dt = rate * (inlet - m)``, over ``dt``.

    ``rate = Q / V = 1 / tau >= 0`` and ``inlet`` are held constant over the step
    (zero-order hold): ``m_next = f * m + (1 - f) * inlet`` with ``f = exp(-rate * dt)``.
    ``1 - f`` is evaluated as ``-expm1(-rate * dt)`` to avoid cancellation. ``rate = 0``
    (closed valve) leaves the state unchanged. The result is a convex combination of
    ``state`` and ``inlet``, so nonnegativity is preserved. Arguments broadcast.

    With a state- or input-dependent ``rate`` frozen over the step this is the frozen-gate
    update of specification §4.7; it is then exact for the frozen coefficient only.
    """
    for name, value in (("dt", dt), ("rate", rate)):
        concrete = _concrete(value)
        if concrete is not None and (np.any(concrete < 0.0) or not np.all(np.isfinite(concrete))):
            raise ValueError(f"{name} must be finite and nonnegative")
    gain = -jnp.expm1(-jnp.asarray(rate) * jnp.asarray(dt))
    state = jnp.asarray(state)
    return state + gain * (jnp.asarray(inlet) - state)


def cstr_bank(
    inputs: jax.Array,
    rates: jax.Array,
    dt: jax.Array | float = 1.0,
    state0: jax.Array | None = None,
) -> jax.Array:
    """Parallel bank of ``K`` inert tanks.

    ``inputs`` has shape ``(T,)`` (one sequence feeding every tank) or ``(T, K)`` (one
    sequence per tank); ``rates`` has shape ``(K,)``; ``dt`` is a scalar or an array of ``T``
    interval lengths (irregular sampling). Returns the states at the end of every interval,
    shape ``(T, K)`` (row ``j`` depends on ``inputs[0..j]`` only).
    """
    inputs = jnp.asarray(inputs)
    rates = jnp.asarray(rates)
    shared = inputs.ndim == 1
    if rates.ndim != 1 or not (shared or (inputs.ndim == 2 and inputs.shape[1] == rates.shape[0])):
        raise ValueError("inputs must have shape (T,) or (T, K) and rates shape (K,)")
    dts = jnp.broadcast_to(jnp.asarray(dt, dtype=inputs.dtype), inputs.shape[:1])
    concrete = _concrete(dt)
    if concrete is not None and (np.any(concrete <= 0.0) or not np.all(np.isfinite(concrete))):
        raise ValueError("dt must be finite and positive")
    if state0 is None:
        state0 = jnp.zeros(rates.shape, dtype=inputs.dtype)

    def body(state, step):
        u, step_dt = step
        state = cstr_step(state, u, step_dt, rates)
        return state, state

    _, states = jax.lax.scan(body, jnp.asarray(state0), (inputs, dts))
    return states


def second_order_batch(x: jax.Array, kappa: jax.Array) -> jax.Array:
    """Analytic batch conversion ``dA/dt = -k A^2`` as a saturating map, ``x / (1 + kappa x)``.

    ``kappa = k * t >= 0`` is the dimensionless group (``k`` is the disappearance
    coefficient, twice the event rate constant of ``2A -> 2B``); ``k`` and ``t`` are not
    separately identifiable from this map. Valid for ``x >= 0`` only: it is a chemical
    saturation, not a general signed activation. The product formed is ``x - A``.
    """
    for name, value in (("x", x), ("kappa", kappa)):
        concrete = _concrete(value)
        if concrete is not None and np.any(concrete < 0.0):
            raise ValueError(f"{name} must be nonnegative")
    x = jnp.asarray(x)
    return x / (1.0 + jnp.asarray(kappa) * x)


# ---------------------------------------------------------------------------- physical mode
def mix_streams(flows: jax.Array, concentrations: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Flow-weighted mixer: ``Q_o = sum_j Q_j``, ``c_o = sum_j Q_j c_j / Q_o``.

    ``flows`` has shape ``(J,)`` (volumetric, nonnegative) and ``concentrations`` shape
    ``(J, S)``. Species fluxes are conserved exactly: ``Q_o c_o = sum_j Q_j c_j``.
    Convention for zero total flow: the outlet is an inactive stream with ``Q_o = 0`` and
    ``c_o = 0`` (no epsilon is added to the balance).
    """
    flows = jnp.asarray(flows)
    concentrations = jnp.asarray(concentrations)
    if flows.ndim != 1 or concentrations.ndim != 2 or concentrations.shape[0] != flows.shape[0]:
        raise ValueError("flows must have shape (J,) and concentrations shape (J, S)")
    concrete = _concrete(flows)
    if concrete is not None and (np.any(concrete < 0.0) or not np.all(np.isfinite(concrete))):
        raise ValueError("flows must be finite and nonnegative")
    total = jnp.sum(flows)
    flux = flows @ concentrations
    active = total > 0.0
    outlet = jnp.where(active, flux / jnp.where(active, total, 1.0), 0.0)
    return total, outlet


def split_stream(
    flow: jax.Array, concentration: jax.Array, fractions: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Conventional splitter: ``Q_k = beta_k Q`` with identical composition in every outlet.

    ``fractions`` (``beta``) has shape ``(K,)``, is nonnegative and sums to 1. Returns
    ``(flows, concentrations)`` of shapes ``(K,)`` and ``(K, S)``.
    """
    fractions = jnp.asarray(fractions)
    concentration = jnp.asarray(concentration)
    if fractions.ndim != 1 or concentration.ndim != 1:
        raise ValueError("fractions must have shape (K,) and concentration shape (S,)")
    _check_fractions("fractions", fractions, axis=0)
    concrete = _concrete(flow)
    if concrete is not None and (concrete < 0.0 or not np.isfinite(concrete)):
        raise ValueError("flow must be finite and nonnegative")
    flows = fractions * jnp.asarray(flow)
    return flows, jnp.broadcast_to(concentration, (fractions.shape[0], concentration.shape[0]))


def separate_species(flux: jax.Array, alpha: jax.Array) -> jax.Array:
    """Ideal species-selective separator: ``j[k, s] = alpha[s, k] * flux[s]``.

    ``flux`` has shape ``(S,)`` (molar flux of every species in the feed) and ``alpha``
    shape ``(S, K)`` with nonnegative rows that sum to 1. Returns outlet fluxes of shape
    ``(K, S)``; every species is accounted for once. This is bookkeeping only and does not
    assert that such a separation is thermodynamically feasible.
    """
    flux = jnp.asarray(flux)
    alpha = jnp.asarray(alpha)
    if flux.ndim != 1 or alpha.ndim != 2 or alpha.shape[0] != flux.shape[0]:
        raise ValueError("flux must have shape (S,) and alpha shape (S, K)")
    _check_fractions("alpha", alpha, axis=1)
    return (alpha * flux[:, None]).T
