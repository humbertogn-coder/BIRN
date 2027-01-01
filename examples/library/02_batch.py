"""Lesson 2 — What changes when the volume of a batch reactor doubles?

        closed vessel, volume V:      A ──k──> B

Equation. The state is the AMOUNT n = c * V. For a first-order reaction dn_A/dt = -k n_A, so

    c_A(t) = c_A(0) * exp(-k t),        n_A(t) + n_B(t) = constant.

The rate constant k has units 1/time, so the volume cancels from the concentration. It does
not cancel from the inventory: a vessel twice as large holds twice the material.

Reference. The analytical exponential above, evaluated with NumPy.

Try this. Run with ``--volume 4``. Predict which printed columns change.

Negative control. For a second-order reaction 2A -> B the SAME amount in twice the volume
reacts more slowly, because concentration, not amount, sets the rate.

What this does not show. "A + B is constant" follows from the one-to-one stoichiometry of
A -> B. In 2A -> B the molecule count falls, and the conserved quantity is n_A + 2 n_B. Always
derive the invariant from the stoichiometry (``birn.conservation_laws``).

Run:  python 02_batch.py [--volume 2] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import birn  # noqa: E402

RATE = 0.5
TIMES = np.linspace(0.0, 4.0, 41)
SOLVER = birn.SolverConfig(method="rk4", rk4_substeps=8)


def run(reactions, volume, rate, initial):
    network = birn.batch_reactor(reactions, volume=volume)
    params = birn.NetworkParameters(rate_constants=jnp.array([rate]))
    trajectory = birn.simulate(
        network, params, jnp.array(initial), TIMES, solver=SOLVER, track_exchange=True
    )
    assert bool(trajectory.success), "the solver reported a failure"
    return trajectory


def main(volume: float = 2.0, out: Path | None = None) -> dict[str, float]:
    decay = birn.motifs.first_order_decay()
    exact = np.exp(-RATE * TIMES)
    runs = {v: run(decay, v, RATE, [1.0, 0.0]) for v in (1.0, volume)}

    print("volume | c_A(4)     | amount A+B (start -> end) | error vs exp(-kt)")
    for v, trajectory in runs.items():
        c_a = np.asarray(trajectory.concentrations[:, 0, 0])
        total = np.asarray(trajectory.amounts.sum(axis=(1, 2)))
        np.testing.assert_allclose(c_a, exact, atol=1e-7, rtol=1e-5)
        np.testing.assert_allclose(total, v, atol=1e-12, rtol=0)
        error = np.abs(c_a - exact).max()
        print(f"{v:6g} | {c_a[-1]:.8f} | {total[0]:10.6f} -> {total[-1]:<12.6f} | {error:.1e}")
    print("Same concentration curve, different inventory: the rate law is first order.")

    # Negative control: second order, equal initial AMOUNT (1) in different volumes.
    dimerization = birn.ReactionNetwork.from_dicts(["A", "B"], [({"A": 2}, {"B": 1})])
    left = {}
    for v in (1.0, 2.0):
        trajectory = run(dimerization, v, RATE, [1.0 / v, 0.0])
        amounts = np.asarray(trajectory.amounts[:, 0])
        np.testing.assert_allclose(amounts @ [1.0, 2.0], 1.0, atol=1e-12, rtol=0)
        # dc/dt = -2 k c^2  =>  c = c0 / (1 + 2 k c0 t)
        np.testing.assert_allclose(amounts[-1, 0], 1.0 / (1 + 2 * RATE * 4.0 / v), rtol=1e-5)
        left[v] = float(amounts[-1, 0])
    print(
        f"Negative control, 2A -> B from 1 unit of A: {left[1.0]:.4f} left in volume 1, "
        f"{left[2.0]:.4f} left in volume 2. Dilution slows a second-order reaction."
    )

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        columns = [TIMES, exact]
        for trajectory in runs.values():
            columns += [trajectory.concentrations[:, 0, 0], trajectory.amounts.sum(axis=(1, 2))]
        header = "time,c_A_exact,c_A_V1,total_V1,c_A_edited,total_edited"
        table = np.column_stack(columns)
        np.savetxt(out / "02_batch.csv", table, delimiter=",", header=header, comments="")
    return {"c_A_end": float(runs[volume].concentrations[-1, 0, 0]), "n_A_left_V2": left[2.0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--volume", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=None, help="write 02_batch.csv here")
    args = parser.parse_args()
    main(args.volume, args.out)
