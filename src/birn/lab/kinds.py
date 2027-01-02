"""Registry of the unit types that a graph may contain.

A *signal* kind stores a feature: it maps input sequences to an output sequence and claims no
material balance. A *physical* kind stores material: it is a compartment of
:class:`birn.CompartmentNetwork`. Every signal kind wraps an existing, separately tested
function of :mod:`birn.plant`. To add one, follow ``docs/EXTENDING.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp

from birn.plant import (
    cascade_rollout,
    cascade_transition,
    cstr_bank,
    delay_line,
    second_order_batch,
    tanks_in_series_rates,
)

__all__ = ["PHYSICAL_KINDS", "SIGNAL_KINDS", "Param", "PhysicalKind", "SignalKind", "catalogue"]


@dataclass(frozen=True)
class Param:
    """Admissible values of one parameter. ``type``: ``float``, ``int`` or ``vector``."""

    type: str = "float"
    minimum: float | None = None
    exclusive: bool = False
    trainable: tuple[str, ...] = ()
    meaning: str = ""

    @property
    def expected(self) -> str:
        noun = {"float": "a finite number", "int": "an integer", "vector": "a list of numbers"}
        text = noun[self.type]
        if self.minimum is not None:
            text += f" {'>' if self.exclusive else '>='} {self.minimum:g}"
        return text


@dataclass(frozen=True)
class SignalKind:
    """A causal unit.

    ``apply(params, initial, inputs, dt)`` receives one array of shape ``(T, d)`` per input
    port and returns ``(output, states)`` with shapes ``(T, width)`` and ``(T, state_size)``.
    Row ``j`` may depend on input rows ``0..j`` only. ``dt`` is a scalar or has shape ``(T,)``.
    """

    name: str
    equation: str
    params: dict[str, Param]
    apply: Callable[..., tuple[jax.Array, jax.Array]]
    ports: tuple[str, ...] | None = ("in",)  # None: numbered ports in1, in2, ...
    width: Callable[[list[int]], int] = lambda widths: widths[0]
    state_size: Callable[[dict[str, Any], int], int] = lambda params, width: 0
    has_initial: bool = False
    domain: str = "any finite input"
    solver: str = "exact for an input held constant over each interval"
    tests: str = ""
    status: str = "core"


@dataclass(frozen=True)
class PhysicalKind:
    """A well-mixed compartment; ``feed`` is ``optional``, ``required`` or ``forbidden``."""

    name: str
    equation: str
    feed: str
    tests: str = ""
    status: str = "core"
    domain: str = "nonnegative concentrations, rate constants, flows and conductances"
    solver: str = "birn.SolverConfig (adaptive tsit5 by default)"
    params: dict[str, Param] = field(default_factory=dict)


# ------------------------------------------------------------------------ signal operators
def _no_state(x: jax.Array) -> jax.Array:
    return jnp.zeros((x.shape[0], 0), dtype=x.dtype)


def _tank(params, initial, inputs, dt):
    (u,) = inputs
    rates = jnp.broadcast_to(jnp.asarray(params["rate"], dtype=u.dtype), (u.shape[1],))
    states = cstr_bank(u, rates, dt, initial)
    return states, states


def _cascade(params, initial, inputs, dt):
    (u,) = inputs
    steps, width = u.shape
    stages = params["stages"]
    rates = tanks_in_series_rates(stages, params["tau"]).astype(u.dtype)
    start = initial.reshape(stages, width)
    if jnp.ndim(dt) == 0:
        rows = jax.vmap(
            lambda channel, state: cascade_rollout(channel, rates, dt, state),
            in_axes=(1, 1),
            out_axes=2,
        )(u, start)
    else:  # unequal intervals: one exact transition per interval
        transitions, gains = jax.vmap(lambda h: cascade_transition(rates, h))(dt)

        def body(state, step):
            transition, gain, row = step
            state = transition @ state + gain[:, None] * row[None, :]
            return state, state

        _, rows = jax.lax.scan(body, start, (transitions, gains, u))
    return rows[:, -1, :], rows.reshape(steps, stages * width)


def _delay(params, initial, inputs, dt):
    del initial, dt  # a delay counts samples, not time
    (u,) = inputs
    steps, width = u.shape
    lag = params["lag"]
    # Taps 0..lag-1 are the samples still stored after each interval; tap lag is the output.
    taps = jnp.arange(lag + 1, dtype=u.dtype)
    history, _ = delay_line(u, taps, max_delay=lag, fill=0.0)
    padded = jnp.arange(steps)[:, None] < jnp.arange(lag + 1)[None, :]
    history = jnp.where(padded[:, :, None], params["padding"], history)
    return history[:, lag, :], history[:, :lag, :].reshape(steps, lag * width)


def _batch_map(params, initial, inputs, dt):
    del initial, dt
    (u,) = inputs
    return second_order_batch(u, params["kappa"]), _no_state(u)


def _concat(params, initial, inputs, dt):
    del params, initial, dt
    joined = jnp.concatenate(inputs, axis=1)
    return joined, _no_state(joined)


def _mix(params, initial, inputs, dt):
    del initial, dt
    mixed = jnp.tensordot(jnp.asarray(params["weights"]), jnp.stack(inputs), axes=1)
    return mixed, _no_state(mixed)


_POSITIVE = ("softplus", "bounded")

SIGNAL_KINDS: dict[str, SignalKind] = {
    kind.name: kind
    for kind in (
        SignalKind(
            name="tank",
            equation="dz/dt = rate * (u - z)",
            params={
                "rate": Param(minimum=0.0, trainable=_POSITIVE, meaning="1 / residence time"),
            },
            apply=_tank,
            state_size=lambda params, width: width,
            has_initial=True,
            tests="tests/test_plant_units.py, tests/library/test_lab_signal.py",
        ),
        SignalKind(
            name="cascade",
            equation="dx_k/dt = (stages / tau) * (x_(k-1) - x_k), x_0 = u, output x_stages",
            params={
                "stages": Param("int", minimum=1, meaning="number of identical tanks"),
                "tau": Param(
                    minimum=0.0,
                    exclusive=True,
                    trainable=_POSITIVE,
                    meaning="total mean residence time",
                ),
            },
            apply=_cascade,
            state_size=lambda params, width: params["stages"] * width,
            has_initial=True,
            tests="tests/test_plant_cascade.py, tests/library/test_lab_signal.py",
        ),
        SignalKind(
            name="delay",
            equation="z[j] = u[j - lag], or padding when j < lag",
            params={
                "lag": Param("int", minimum=0, meaning="whole samples"),
                "padding": Param(meaning="value before the first sample"),
            },
            apply=_delay,
            state_size=lambda params, width: params["lag"] * width,
            solver="exact shift by whole samples, whatever the interval lengths",
            tests="tests/test_plant_delay.py, tests/library/test_lab_signal.py",
        ),
        SignalKind(
            name="batch_map",
            equation="z = u / (1 + kappa * u)",
            params={
                "kappa": Param(minimum=0.0, trainable=_POSITIVE, meaning="rate constant * time"),
            },
            apply=_batch_map,
            domain="nonnegative input (checked at every run)",
            solver="algebraic",
            tests="tests/test_plant_units.py, tests/library/test_lab_signal.py",
        ),
        SignalKind(
            name="concat",
            equation="z = [in1, in2, ...]",
            params={},
            apply=_concat,
            ports=None,
            width=sum,
            solver="algebraic",
            tests="tests/library/test_lab_signal.py",
        ),
        SignalKind(
            name="mix",
            equation="z = sum_i weights[i] * in_i",
            params={
                "weights": Param(
                    "vector",
                    trainable=("identity", "softmax"),
                    meaning="one weight per port; signed weights are allowed",
                ),
            },
            apply=_mix,
            ports=None,
            solver="algebraic",
            tests="tests/library/test_lab_signal.py",
        ),
    )
}

_BALANCE = "dn/dt = V S r(c) + exchange"
PHYSICAL_KINDS: dict[str, PhysicalKind] = {
    kind.name: kind
    for kind in (
        PhysicalKind(
            name="compartment",
            equation=f"{_BALANCE} + F (c_in - c), with F = 0 when there is no feed",
            feed="optional",
            tests="tests/test_reactors.py, tests/library/test_lab_physical.py",
        ),
        PhysicalKind(
            name="batch",
            equation=f"{_BALANCE}; no external flow is accepted",
            feed="forbidden",
            tests="tests/test_reactors.py, tests/library/test_lab_physical.py",
        ),
        PhysicalKind(
            name="cstr",
            equation=f"{_BALANCE} + F (c_in - c), inflow = outflow = F",
            feed="required",
            tests="tests/test_reactors.py, tests/library/test_lab_physical.py",
        ),
    )
}


def catalogue() -> list[dict[str, str]]:
    """One record per registered kind: mode, ports, parameters, domain, solver, tests, status."""
    records = []
    for kind in SIGNAL_KINDS.values():
        records.append(
            {
                "kind": kind.name,
                "mode": "signal",
                "ports": ", ".join(kind.ports) if kind.ports else "in1, in2, ...",
                "parameters": "; ".join(f"{k}: {p.expected}" for k, p in kind.params.items()),
                "equation": kind.equation,
                "domain": kind.domain,
                "solver": kind.solver,
                "outputs": "out",
                "tests": kind.tests,
                "status": kind.status,
            }
        )
    for physical in PHYSICAL_KINDS.values():
        records.append(
            {
                "kind": physical.name,
                "mode": "physical",
                "ports": "passive and directed edges",
                "parameters": f"volume > 0; initial_c; k; feed ({physical.feed})",
                "equation": physical.equation,
                "domain": physical.domain,
                "solver": physical.solver,
                "outputs": "one concentration per species",
                "tests": physical.tests,
                "status": physical.status,
            }
        )
    return records
