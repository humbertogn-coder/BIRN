"""Small feature models composed from the plant primitives (BIRN-Plant Phases 2-3).

Every constructor returns ``(params, features, info, describe)``:

* ``params``: dict of trainable arrays (empty for fixed models);
* ``features(params, inputs) -> (T, F)`` for a scalar input sequence of shape ``(T,)`` or
  ``(T, 1)``; row ``j`` depends on ``inputs[0..j]`` only; the features feed a linear readout;
* ``info``: ``PlantInfo`` with the three counts of ``docs/PLANT_PROTOCOL.md`` §2;
* ``describe(params) -> dict`` of the physical parameter values (delays, time constants).

Signal mode throughout: features are dimensionless and inputs must be nonnegative for the
reaction units.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from birn.kinetics import inverse_positive, positive
from birn.plant.cascade import cascade_rollout, gamma_memory_rollout, tanks_in_series_rates
from birn.plant.delay import delay_line
from birn.plant.reaction import reaction_cstr_rollout, weak_reaction_rollout
from birn.plant.units import bounded_time_constant, cstr_bank
from birn.solvers import SolverConfig

__all__ = [
    "PlantInfo",
    "make_cascade",
    "make_delay_bank",
    "make_gamma_memory",
    "make_hybrid",
    "make_linear_plant",
    "make_tank_bank",
    "make_tapped_delay",
]


class PlantInfo(NamedTuple):
    n_features: int
    n_latent_states: int
    n_buffer_samples: int


def _sequence(inputs: jax.Array) -> jax.Array:
    inputs = jnp.asarray(inputs)
    if inputs.ndim == 2 and inputs.shape[1] == 1:
        return inputs[:, 0]
    if inputs.ndim != 1:
        raise ValueError("inputs must have shape (T,) or (T, 1)")
    return inputs


def _logit(fraction) -> jax.Array:
    fraction = jnp.asarray(fraction)
    return jnp.log(fraction) - jnp.log1p(-fraction)


def _interior_grid(n: int, upper: float) -> np.ndarray:
    """``n`` points evenly spread strictly inside ``(0, upper)``."""
    return (np.arange(n) + 0.5) / n * upper


def _to_list(value) -> list[float]:
    return [float(v) for v in np.asarray(value).reshape(-1)]


# ------------------------------------------------------------------------------- delays
def make_tapped_delay(n_taps: int):
    """Fixed taps at lags ``0 .. n_taps - 1`` (the classical tapped delay line)."""
    delays = jnp.arange(n_taps, dtype=float)

    def features(params, inputs):
        del params
        return delay_line(_sequence(inputs), delays, max(n_taps - 1, 0))[0]

    return {}, features, PlantInfo(n_taps, 0, n_taps), lambda params: {}


def make_delay_bank(n_taps: int, max_delay: int, trainable: bool):
    """``n_taps`` interpolated taps in ``[0, max_delay]``, initialised evenly; optionally trained.

    Trainable delays are ``max_delay * sigmoid(raw)``.
    """
    initial = _interior_grid(n_taps, float(max_delay))
    params = {"raw_delay": _logit(initial / max_delay)} if trainable else {}

    def delays_of(params):
        if trainable:
            return max_delay * jax.nn.sigmoid(params["raw_delay"])
        return jnp.asarray(initial)

    def features(params, inputs):
        return delay_line(_sequence(inputs), delays_of(params), max_delay)[0]

    info = PlantInfo(n_taps, 0, max_delay + 2)
    return params, features, info, lambda params: {"delays": _to_list(delays_of(params))}


# -------------------------------------------------------------------------------- tanks
def make_tank_bank(
    key: jax.Array,
    n_tanks: int,
    trainable: bool,
    init: str = "logspaced",
    init_range: tuple[float, float] = (0.5, 60.0),
    tau_bounds: tuple[float, float] = (0.2, 100.0),
):
    """Parallel inert tanks. ``init``: ``"logspaced"`` or ``"random"`` (log-uniform, seeded)."""
    low, high = init_range
    if init == "logspaced":
        tau0 = np.geomspace(low, high, n_tanks) if n_tanks > 1 else np.array([np.sqrt(low * high)])
    elif init == "random":
        tau0 = np.exp(np.asarray(jax.random.uniform(key, (n_tanks,))) * np.log(high / low)) * low
    else:
        raise ValueError(f"unknown init {init!r}")
    lo, hi = tau_bounds
    params = {"raw_tau": _logit((tau0 - lo) / (hi - lo))} if trainable else {}

    def taus_of(params):
        if trainable:
            return bounded_time_constant(params["raw_tau"], lo, hi)
        return jnp.asarray(tau0)

    def features(params, inputs):
        return cstr_bank(_sequence(inputs), 1.0 / taus_of(params))

    info = PlantInfo(n_tanks, n_tanks, 0)
    return params, features, info, lambda params: {"time_constants": _to_list(taus_of(params))}


def make_cascade(
    n_tanks: int,
    mode: str,
    total_time: float | None = None,
    total_bounds: tuple[float, float] = (1.0, 120.0),
    stage_bounds: tuple[float, float] = (0.05, 20.0),
):
    """Inert tanks in series read out at every stage.

    ``mode``: ``"fixed"`` (identical stages, total mean residence time ``total_time``),
    ``"total"`` (identical stages, trainable total time) or ``"stage"`` (one trainable time
    constant per stage, initialised at ``total_time / n_tanks``).
    """
    total_time = float(n_tanks) if total_time is None else float(total_time)
    if mode == "fixed":
        params = {}
    elif mode == "total":
        lo, hi = total_bounds
        params = {"raw_total": _logit((total_time - lo) / (hi - lo))}
    elif mode == "stage":
        lo, hi = stage_bounds
        params = {
            "raw_stage": jnp.full((n_tanks,), _logit((total_time / n_tanks - lo) / (hi - lo)))
        }
    else:
        raise ValueError(f"unknown mode {mode!r}")

    def stage_taus(params):
        if mode == "stage":
            return bounded_time_constant(params["raw_stage"], *stage_bounds)
        total = total_time
        if mode == "total":
            total = bounded_time_constant(params["raw_total"], *total_bounds)
        return 1.0 / tanks_in_series_rates(n_tanks, total)

    def features(params, inputs):
        return cascade_rollout(_sequence(inputs), 1.0 / stage_taus(params))

    def describe(params):
        taus = np.asarray(stage_taus(params))
        return {
            "total_time": float(taus.sum()),
            "stage_min": float(taus.min()),
            "stage_max": float(taus.max()),
        }

    return params, features, PlantInfo(n_tanks, n_tanks, 0), describe


def make_gamma_memory(n_taps: int, trainable: bool, mu: float = 0.5):
    """Discrete gamma memory with taps ``x_0 .. x_{K-1}``; ``mu = sigmoid(raw)`` if trained."""
    params = {"raw_mu": _logit(mu)} if trainable else {}

    def mu_of(params):
        return jax.nn.sigmoid(params["raw_mu"]) if trainable else jnp.asarray(mu)

    def features(params, inputs):
        return gamma_memory_rollout(_sequence(inputs), mu_of(params), n_taps)

    # x_0 is the current input; the remaining taps are recursive states.
    info = PlantInfo(n_taps, n_taps - 1, 0)
    return params, features, info, lambda params: {"mu": float(mu_of(params))}


# ----------------------------------------------------------------------------- composites
def make_linear_plant(key: jax.Array, n_taps: int, n_tanks: int, n_stages: int, max_delay: int):
    """Learned delay taps + learned tank bank + tanks in series with learned total time."""
    p_delay, f_delay, i_delay, d_delay = make_delay_bank(n_taps, max_delay, trainable=True)
    p_bank, f_bank, i_bank, d_bank = make_tank_bank(key, n_tanks, trainable=True)
    p_line, f_line, i_line, d_line = make_cascade(n_stages, "total")
    params = {"delay": p_delay, "bank": p_bank, "line": p_line}

    def features(params, inputs):
        return jnp.concatenate(
            [
                f_delay(params["delay"], inputs),
                f_bank(params["bank"], inputs),
                f_line(params["line"], inputs),
            ],
            axis=1,
        )

    info = PlantInfo(
        n_taps + n_tanks + n_stages,
        i_bank.n_latent_states + i_line.n_latent_states,
        i_delay.n_buffer_samples,
    )

    def describe(params):
        return {**d_delay(params["delay"]), **d_bank(params["bank"]), **d_line(params["line"])}

    return params, features, info, describe


def make_hybrid(
    key: jax.Array,
    n_taps: int,
    n_tanks: int,
    n_units: int,
    max_delay: int,
    kind: str,
    solver: SolverConfig | None = None,
    unit_tau_bounds: tuple[float, float] = (0.2, 20.0),
):
    """Delay taps + tank bank + ``n_units`` interaction units, all trainable.

    Every unit receives two delayed copies of the input (learned delays ``tau_a``, ``tau_b``)
    and contributes one feature:

    * ``kind="kinetic"``: product concentration ``P`` of ``A + B <-> P`` in a mixed tank
      (``birn.plant.reaction``; numerical integration, ``solver`` required);
    * ``kind="weak"``: the closed-form weak-reaction limit of the same unit (reactants not
      depleted; ``birn.plant.reaction.weak_reaction_rollout``);
    * ``kind="product"``: the explicit product ``a_in * b_in`` of the two taps passed through
      an exact inert tank with the same time constant (a generic lag-product unit).
    """
    if kind not in ("kinetic", "weak", "product"):
        raise ValueError(f"unknown kind {kind!r}")
    if kind == "kinetic" and solver is None:
        raise ValueError("the kinetic units need a solver configuration")
    k_bank, k_a, k_kf = jax.random.split(key, 3)
    p_delay, f_delay, i_delay, d_delay = make_delay_bank(n_taps, max_delay, trainable=True)
    p_bank, f_bank, i_bank, d_bank = make_tank_bank(k_bank, n_tanks, trainable=True)
    lo, hi = unit_tau_bounds
    unit = {
        # tau_a starts near the present (0-2 intervals), tau_b spread over the whole buffer.
        "raw_delay_a": _logit((0.05 + 1.95 * jax.random.uniform(k_a, (n_units,))) / max_delay),
        "raw_delay_b": _logit(_interior_grid(n_units, float(max_delay)) / max_delay),
        "raw_tau": jnp.full((n_units,), _logit((1.0 - lo) / (hi - lo))),
    }
    if kind == "kinetic":
        unit["raw_kf"] = inverse_positive(
            jnp.exp(jax.random.uniform(k_kf, (n_units,), minval=np.log(0.5), maxval=np.log(2.0)))
        )
        unit["raw_kr"] = inverse_positive(jnp.full((n_units,), 0.1))
    params = {"delay": p_delay, "bank": p_bank, "unit": unit}

    def unit_values(unit):
        values = {
            "delay_a": max_delay * jax.nn.sigmoid(unit["raw_delay_a"]),
            "delay_b": max_delay * jax.nn.sigmoid(unit["raw_delay_b"]),
            "tau": bounded_time_constant(unit["raw_tau"], lo, hi),
        }
        if kind == "kinetic":
            values["kf"] = positive(unit["raw_kf"])
            values["kr"] = positive(unit["raw_kr"])
        return values

    def features(params, inputs):
        u = _sequence(inputs)
        values = unit_values(params["unit"])
        feeds = delay_line(u, jnp.concatenate([values["delay_a"], values["delay_b"]]), max_delay)[0]
        a_in, b_in = feeds[:, :n_units], feeds[:, n_units:]
        if kind == "kinetic":
            states = reaction_cstr_rollout(
                a_in, b_in, values["kf"], values["kr"], 1.0 / values["tau"], solver
            )
            interaction = states[:, :, 2]
        elif kind == "weak":
            interaction = weak_reaction_rollout(a_in, b_in, 1.0 / values["tau"])
        else:
            interaction = cstr_bank(a_in * b_in, 1.0 / values["tau"])
        return jnp.concatenate(
            [f_delay(params["delay"], u), f_bank(params["bank"], u), interaction], axis=1
        )

    latent = i_bank.n_latent_states + {"kinetic": 3, "weak": 3, "product": 1}[kind] * n_units
    info = PlantInfo(n_taps + n_tanks + n_units, latent, i_delay.n_buffer_samples)

    def describe(params):
        values = {name: _to_list(v) for name, v in unit_values(params["unit"]).items()}
        return {**d_delay(params["delay"]), **d_bank(params["bank"]), "units": values}

    return params, features, info, describe
