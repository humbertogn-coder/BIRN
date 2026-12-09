"""BIRN-Physics: mechanism-structured reaction models with named species.

:class:`LiMetalCycleModel` is a first, deliberately simple mass-action hypothesis for
lithium-metal plating/stripping coulombic efficiency. It is *not* the mechanism of the
synthetic generator in :mod:`birn.synthetic_li_metal` (which is not mass action); it is the
kind of reduced model a domain expert could write down.

Species (single well-mixed compartment, plated capacity normalized to 1)::

    L   active plated lithium (charge equivalents)       B   bare surface sites
    Pv  passivated sites                                  S   lithium consumed in SEI
    D   dead (isolated) lithium                           E   electrolyte reservoir
    X   depleted-electrolyte product                      J   current density (catalyst, held)

Reactions (elementary mass action, trainable positive rate constants)::

    sei:    L + B  -> S + Pv      SEI forms on bare sites and passivates them
    crack:  Pv + J -> B + J       current-induced re-exposure of sites
    dead:   L + J  -> D + J       current-promoted isolation of lithium
    rec:    D      -> L           reconnection of dead lithium
    elec:   L + E  -> S + X       slow electrolyte reduction (depletes E)
    dry:    L + X  -> D + X       dry-out promotes isolation

Invariants within a cycle: ``L + S + D`` (lithium charge), ``B + Pv`` (sites), ``E + X``
(electrolyte), ``J``. Each cycle: ``L`` is set to the plated capacity (1) and ``J`` to the
cycle's current density, the network reacts for one normalized time unit, the coulombic
efficiency is ``CE = L(end) / 1`` and the remaining ``L`` is stripped (set to 0). All other
species carry over, so SEI, dead lithium and electrolyte are cumulative, inspectable states.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from birn.network import TRAINING_SOLVER
from birn.reactors import CompartmentNetwork, NetworkParameters, make_vector_field
from birn.solvers import SolverConfig, solve
from birn.stoichiometry import ReactionNetwork

__all__ = [
    "FADE_SPECIES",
    "LI_METAL_SPECIES",
    "FullCellFadeModel",
    "LiMetalCycleModel",
    "fade_reactions",
    "li_metal_reactions",
]

LI_METAL_SPECIES = ("L", "B", "Pv", "S", "D", "E", "X", "J")
RATE_NAMES = ("sei", "crack", "dead", "rec", "elec", "dry")
_INITIAL_RATES = (1.0, 0.05, 0.003, 0.03, 0.003, 0.01)
_INITIAL_SITES = 0.1


def li_metal_reactions() -> ReactionNetwork:
    return ReactionNetwork.from_dicts(
        LI_METAL_SPECIES,
        [
            ({"L": 1, "B": 1}, {"S": 1, "Pv": 1}),
            ({"Pv": 1, "J": 1}, {"B": 1, "J": 1}),
            ({"L": 1, "J": 1}, {"D": 1, "J": 1}),
            ({"D": 1}, {"L": 1}),
            ({"L": 1, "E": 1}, {"S": 1, "X": 1}),
            ({"L": 1, "X": 1}, {"D": 1, "X": 1}),
        ],
        reaction_names=RATE_NAMES,
    )


@dataclass(frozen=True, eq=False)
class LiMetalCycleModel:
    """Cycle-resolved CE model with shared kinetics and two per-cell latent effects.

    Global parameters: six log rate constants and the log bare-site density. Per-cell
    latent ``z = (z_iso, z_el)``: ``exp(z_iso)`` multiplies the two isolation rate constants
    (``dead``, ``dry``) and ``exp(z_el)`` multiplies the initial electrolyte amount (1).
    """

    solver: SolverConfig = field(default_factory=lambda: TRAINING_SOLVER)
    network: CompartmentNetwork = field(
        default_factory=lambda: CompartmentNetwork(li_metal_reactions(), 1)
    )

    def init(self, key: jax.Array, jitter: float = 0.2) -> dict:
        """Order-of-magnitude initial guesses with log-normal jitter (not fitted values)."""
        k_rates, k_sites = jax.random.split(key)
        log_rates = jnp.log(jnp.array(_INITIAL_RATES)) + jitter * jax.random.normal(k_rates, (6,))
        log_sites = jnp.log(_INITIAL_SITES) + jitter * jax.random.normal(k_sites, ())
        return {"log_rates": log_rates, "log_sites": log_sites}

    def initial_state(self, params: dict, z: jax.Array) -> jax.Array:
        sites = jnp.exp(params["log_sites"])
        zero = jnp.zeros((), dtype=sites.dtype)
        # L, B, Pv, S, D, E, X, J
        return jnp.stack([zero, sites, zero, zero, zero, jnp.exp(z[1]), zero, zero])[None, :]

    def rate_constants(self, params: dict, z: jax.Array) -> jax.Array:
        scale = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0]) * z[0]
        return jnp.exp(params["log_rates"] + scale)

    def simulate(
        self, params: dict, z: jax.Array, current: jax.Array, n_cycles: int
    ) -> tuple[jax.Array, jax.Array]:
        """Return ``(ce, states)``: CE per cycle ``(n_cycles,)`` and the end-of-cycle
        amounts ``(n_cycles, 8)`` (before stripping ``L``). NaN if a solve fails."""
        f = make_vector_field(self.network)
        net_params = NetworkParameters(rate_constants=self.rate_constants(params, z))
        ts = jnp.array([0.0, 1.0])
        i_l, i_j = LI_METAL_SPECIES.index("L"), LI_METAL_SPECIES.index("J")

        def cycle(state, _):
            state = state.at[0, i_l].set(1.0).at[0, i_j].set(current)
            result = solve(f, state, ts, net_params, self.solver)
            end = jnp.where(result.success, result.ys[-1], jnp.nan)
            return end.at[0, i_l].set(0.0), (end[0, i_l], end[0])

        _, (ce, states) = jax.lax.scan(cycle, self.initial_state(params, z), None, length=n_cycles)
        return ce, states


# ---------------------------------------------------------------------------- full-cell fade
FADE_SPECIES = ("A", "I", "N", "E", "X", "J")
FADE_RATE_NAMES = ("act", "fade", "rate", "elec", "dry", "dry2")
_FADE_INITIAL_RATES = (1.0, 0.03, 0.03, 0.2, 0.1, 1.0)  # per 100 cycles
_FADE_INITIAL_RESERVE = 0.03


def fade_reactions() -> ReactionNetwork:
    return ReactionNetwork.from_dicts(
        FADE_SPECIES,
        [
            ({"N": 1}, {"A": 1}),
            ({"A": 1}, {"I": 1}),
            ({"A": 1, "J": 1}, {"I": 1, "J": 1}),
            ({"A": 1, "E": 1}, {"A": 1, "X": 1}),
            ({"A": 1, "X": 1}, {"I": 1, "X": 1}),
            ({"A": 1, "X": 2}, {"I": 1, "X": 2}),
        ],
        reaction_names=FADE_RATE_NAMES,
    )


@dataclass(frozen=True, eq=False)
class FullCellFadeModel:
    """Capacity-fade hypothesis for full cells with excess lithium (mass action, named species).

    The independent variable is the cycle number (time unit = 100 cycles). Species::

        A  accessible capacity (fraction of the initial capacity; the observable)
        I  inaccessible capacity          N  not-yet-activated capacity (wetting/activation)
        E  electrolyte reservoir          X  depleted-electrolyte product
        J  normalized charge rate (catalyst, constant)

    Reactions::

        act:   N -> A            early activation (capacity can rise at the start)
        fade:  A -> I            baseline loss of accessible capacity
        rate:  A + J -> I + J    charge-rate-dependent loss
        elec:  A + E -> A + X    cycling consumes electrolyte
        dry:   A + X -> I + X    electrolyte depletion accelerates the loss ...
        dry2:  A + 2X -> I + 2X  ... increasingly so (knee)

    Invariants: ``A + I + N``, ``E + X``, ``J``. Global parameters: six log rate constants
    and the log activation reserve ``N(0)``. Per-cell latent ``z = (z_level, z_fade, z_el)``:
    ``A(0) = exp(z_level)``, ``exp(z_fade)`` multiplies the ``fade`` and ``rate`` constants
    and ``E(0) = exp(z_el)``. This is a phenomenological mechanism (no voltage or impedance
    model); its states are hypotheses, not measurements.
    """

    solver: SolverConfig = field(default_factory=lambda: TRAINING_SOLVER)
    network: CompartmentNetwork = field(
        default_factory=lambda: CompartmentNetwork(fade_reactions(), 1)
    )

    def init(self, key: jax.Array, jitter: float = 0.0) -> dict:
        k_rates, k_reserve = jax.random.split(key)
        log_rates = jnp.log(jnp.array(_FADE_INITIAL_RATES))
        log_rates = log_rates + jitter * jax.random.normal(k_rates, (6,))
        log_reserve = jnp.log(_FADE_INITIAL_RESERVE) + jitter * jax.random.normal(k_reserve, ())
        return {"log_rates": log_rates, "log_reserve": log_reserve}

    def simulate(
        self, params: dict, z: jax.Array, charge_rate: jax.Array, n_cycles: int
    ) -> tuple[jax.Array, jax.Array]:
        """Return accessible capacity ``(n_cycles,)`` after cycles ``1..n_cycles`` and all
        species amounts ``(n_cycles, 6)``. NaN if the solve fails."""
        scale = jnp.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]) * z[1]
        net_params = NetworkParameters(rate_constants=jnp.exp(params["log_rates"] + scale))
        zero = jnp.zeros((), dtype=z.dtype)
        state = jnp.stack(
            [
                jnp.exp(z[0]),
                zero,
                jnp.exp(params["log_reserve"]),
                jnp.exp(z[2]),
                zero,
                jnp.asarray(charge_rate, dtype=z.dtype),
            ]
        )[None, :]
        ts = jnp.arange(0, n_cycles + 1) / 100.0
        result = solve(make_vector_field(self.network), state, ts, net_params, self.solver)
        states = jnp.where(result.success, result.ys[1:, 0, :], jnp.nan)
        return states[:, 0], states
