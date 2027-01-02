"""Lesson 3 — Why do two connected vessels settle at 1/3 mol/L instead of 1/2?

        [ left, V = 1 L, c_A = 1 mol/L ] <──g──> [ right, V = 2 L, empty ]

Equation. The flux from left to right is J = g * (c_left - c_right), with g in L/s. It
leaves one vessel and enters the other:

    dn_left/dt = -J,     dn_right/dt = +J.

Exchange stops when the CONCENTRATIONS are equal, and 1 mol in 3 L is 1/3 mol/L. The
difference in concentration decays as exp(-g (1/V_left + 1/V_right) t).

Reference. That closed-form solution.

Try this. Run with ``--right-volume 1``. The vessels are then identical and must meet at 1/2.

Negative control. With g = 0 nothing moves.

What this does not show. This is solute crossing a membrane. No bulk liquid flows, so the
volumes are fixed. A pumped stream between vessels would need its own volume balance.

Run:  python 03_exchange.py [--right-volume 2] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import birn  # noqa: E402

CONDUCTANCE = 0.4
TIMES = np.linspace(0.0, 20.0, 41)
SOLVER = birn.SolverConfig(method="tsit5", rtol=1e-10, atol=1e-12)


def run(conductance, volumes):
    network = birn.CompartmentNetwork(
        birn.ReactionNetwork.inert(["A"]),
        n_compartments=2,
        volumes=volumes,
        passive_edges=[(0, 1)],
    )
    params = birn.NetworkParameters(
        rate_constants=jnp.zeros(0), passive_conductance=jnp.array([[conductance]])
    )
    trajectory = birn.simulate(network, params, jnp.array([[1.0], [0.0]]), TIMES, solver=SOLVER)
    assert bool(trajectory.success), "the solver reported a failure"
    return trajectory


def exact(conductance, volumes):
    v_left, v_right = volumes
    equilibrium = v_left / (v_left + v_right)  # 1 mol/L initially, in the left vessel only
    gap = np.exp(-conductance * (1 / v_left + 1 / v_right) * TIMES)
    left = equilibrium + gap * v_right / (v_left + v_right)
    return np.column_stack([left, left - gap])


def main(right_volume: float = 2.0, out: Path | None = None) -> np.ndarray:
    volumes = (1.0, right_volume)
    trajectory = run(CONDUCTANCE, volumes)
    concentrations = np.asarray(trajectory.concentrations[:, :, 0])
    amounts = np.asarray(trajectory.amounts[:, :, 0])
    reference = exact(CONDUCTANCE, volumes)
    np.testing.assert_allclose(concentrations, reference, atol=1e-7, rtol=1e-5)
    np.testing.assert_allclose(amounts.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    flux = CONDUCTANCE * (concentrations[:, 0] - concentrations[:, 1])

    print("time | c_left   | c_right  | n_left   | n_right  | flux left->right (mol/s)")
    for j in (0, 2, 10, 40):
        row = [*concentrations[j], *amounts[j], flux[j]]
        print(f"{TIMES[j]:4.0f} | " + " | ".join(f"{value:.6f}" for value in row))
    print(f"Common final concentration predicted by the balance: {1 / sum(volumes):.6f} mol/L")
    print(f"Largest error against the closed form: {np.abs(concentrations - reference).max():.1e}")
    print(f"Largest drift of the total amount: {np.abs(amounts.sum(axis=1) - 1).max():.1e} mol")

    closed = np.asarray(run(0.0, volumes).concentrations[:, :, 0])
    assert np.all(closed == closed[0]), "no conductance, no transfer"
    print("Negative control (g = 0): both vessels keep their initial concentration.")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        table = np.column_stack([TIMES, concentrations, amounts, flux, reference])
        header = "time_s,c_left,c_right,n_left,n_right,flux,c_left_exact,c_right_exact"
        np.savetxt(out / "03_exchange.csv", table, delimiter=",", header=header, comments="")
    return concentrations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--right-volume", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=None, help="write 03_exchange.csv here")
    args = parser.parse_args()
    main(args.right_volume, args.out)
