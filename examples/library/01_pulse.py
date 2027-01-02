"""Lesson 1 — Which tank reacts faster to a pulse, and which one remembers it longer?

        pulse u(t) ──┬──> [ fast tank, rate 1.00 ] ──> z_fast
                     └──> [ slow tank, rate 0.25 ] ──> z_slow

Equation. A well-mixed tank with inflow = outflow obeys dz/dt = rate * (u - z). The rate is
flow / volume, so 1 / rate is the residence time. With the input held constant over an
interval of length dt the exact solution is

    z_next = z + (1 - exp(-rate * dt)) * (u - z).

Time convention. Input row j is held over interval j and state row j is the value at the
END of that interval, so a prediction never uses a later input.

Reference. The states are compared with a scalar recurrence written here with ``math.exp``,
which shares no code with the library, and with the closed-form response to the pulse.

Try this. Before running with ``--slow-rate 1.0``, predict the sign of every difference
between the two columns. (Both tanks then have the same residence time.)

Negative control. ``rate = 0`` is a closed valve: the state must never move.

What this does not show. Two linear tanks are two linear filters. They say nothing about
nonlinear computation, and nothing here was learned from data.

Run:  python 01_pulse.py [--slow-rate 0.25] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from birn.plant import cstr_bank  # noqa: E402

PULSE = [1.0, 1.0, 0.0, 0.0]


def scalar_reference(inputs, rate, dt=1.0):
    """Independent recurrence: plain Python floats, one tank."""
    state, history = 0.0, []
    for u in inputs:
        state = state * math.exp(-rate * dt) + u * (1.0 - math.exp(-rate * dt))
        history.append(state)
    return history


def main(slow_rate: float = 0.25, out: Path | None = None) -> np.ndarray:
    rates = [1.0, slow_rate]
    states = np.asarray(cstr_bank(jnp.array(PULSE), jnp.array(rates), dt=1.0))
    reference = np.column_stack([scalar_reference(PULSE, rate) for rate in rates])
    error = float(np.abs(states - reference).max())
    assert error <= 1e-9, f"the tank update disagrees with the scalar reference: {error:.1e}"

    # Closed form at the end: fill for 2 time units, then wash out for 2.
    closed_form = [(1 - math.exp(-2 * r)) * math.exp(-2 * r) for r in rates]
    np.testing.assert_allclose(states[-1], closed_form, atol=1e-9, rtol=0)

    print(f"interval end | pulse | fast (rate 1) | slow (rate {slow_rate:g})")
    for j, (u, row) in enumerate(zip(PULSE, states, strict=True)):
        print(f"{j + 1:12d} | {u:5.1f} | {row[0]:13.6f} | {row[1]:.6f}")
    full, left = states[1], states[-1]
    faster = "fast" if full[0] > full[1] else "neither"
    keeper = "slow" if left[1] > left[0] else "neither"
    print(f"Fills more during the pulse: {faster}. Retains more at the end: {keeper}.")
    print(f"Largest difference from the independent reference: {error:.1e}")

    closed_valve = np.asarray(cstr_bank(jnp.array(PULSE), jnp.array([0.0]), dt=1.0))
    assert np.all(closed_valve == 0.0), "a closed valve must hold its state"
    print("Negative control (rate 0): the state stays at 0.")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        table = np.column_stack([np.arange(1, 5), PULSE, states, reference])
        header = "time_end,pulse,fast,slow,fast_reference,slow_reference"
        np.savetxt(out / "01_pulse.csv", table, delimiter=",", header=header, comments="")
    return states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slow-rate", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=None, help="write 01_pulse.csv here")
    args = parser.parse_args()
    main(args.slow_rate, args.out)
