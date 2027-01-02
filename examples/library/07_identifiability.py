"""Lesson 7 — Can a steady input tell you the residence time of a tank?

        u(t) ──> [ tank, rate unknown ] ──> noisy readings of z(t)

Equation. dz/dt = rate * (u - z). If the tank already sits at z = u, the right-hand side is
zero for EVERY rate. The readings then carry no information about it. The information in a
set of readings is set by the sensitivity s = dz/d(rate):

    standard error of the rate = noise / sqrt(sum of s^2)          (small errors)

so an experiment without sensitivity leaves the rate undetermined, however many readings it has.

Three experiments on the same tank, with the same number of readings:

    settled     u constant, tank already at u
    transient   u constant, tank starts empty
    pulses      u switches between two levels, tank starts settled

Method. Predict the readings for many candidate rates and keep those that fit as well as the
best one, up to what noise explains: SSE(rate) - min SSE <= 3.84 * noise^2, an approximate 95 %
interval for one parameter with known noise. ``lab.fit`` with ``lab.Training`` does this search for
you, also with several parameters (lesson 8).

Reference. A scalar recurrence with ``math`` for the predictions, and the closed-form
sensitivity of the transient, u * t * exp(-rate * t), for the width of its interval.

Try this. Run with ``--true-rate 5``. The tank then settles before the first reading. Predict
which limit of the transient interval disappears.

Negative control. The settled experiment. Its error must not change with the rate at all.

What this does not show. The readings are simulated from the same equation that is fitted, and
the noise level is known. Real data add model error, which these intervals ignore. A narrow
interval means that the experiment constrains the rate of THIS model. It does not show that the
model is right.

Run:  python 07_identifiability.py [--true-rate 0.25] [--noise 0.02] [--out DIRECTORY]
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

STEPS, LEVEL = 48, 0.5
SEEDS = (11, 23, 47)
RATES = np.geomspace(0.01, 20.0, 1201)
EXPERIMENTS = {  # name: (input during each unit interval, state at the start)
    "settled": (np.full(STEPS, LEVEL), LEVEL),
    "transient": (np.full(STEPS, LEVEL), 0.0),
    "pulses": (np.tile([1.0] * 4 + [0.0] * 4, STEPS // 8), LEVEL),
}


def predict(name: str, rates) -> np.ndarray:
    """Readings at the end of every interval, one column per candidate rate."""
    inputs, start = EXPERIMENTS[name]
    rates = jnp.atleast_1d(jnp.asarray(rates, dtype=float))
    return np.asarray(cstr_bank(jnp.asarray(inputs), rates, 1.0, jnp.full(rates.shape, start)))


def scalar_reference(name: str, rate: float) -> list[float]:
    """The same readings without the library."""
    inputs, state = EXPERIMENTS[name]
    history = []
    for u in inputs:
        state += (1.0 - math.exp(-rate)) * (u - state)
        history.append(state)
    return history


def equally_good(loss: np.ndarray, noise: float) -> tuple[float | None, float | None]:
    """Lowest and highest rate that fit as well as the best. ``None``: no limit on the grid."""
    good = np.flatnonzero(loss - loss.min() <= 3.84 * noise**2)
    low = None if good[0] == 0 else float(RATES[good[0]])
    high = None if good[-1] == len(RATES) - 1 else float(RATES[good[-1]])
    return low, high


def coverage(name: str, true_rate: float, noise: float, repeats: int = 2000) -> float:
    """Share of repeated experiments whose interval contains the true rate."""
    truth, candidates = predict(name, true_rate)[:, 0], predict(name, RATES)
    noises = noise * np.random.default_rng(0).standard_normal((repeats, STEPS))
    gap = candidates - truth[:, None]
    # SSE(rate) - SSE(true rate), expanded so that all repeats are evaluated at once.
    excess = np.sum(gap**2, axis=0) - 2.0 * noises @ gap
    best = np.minimum(excess.min(axis=1), 0.0)
    return float(np.mean(-best <= 3.84 * noise**2))


def describe(interval: tuple[float | None, float | None]) -> str:
    low, high = interval
    if low is None and high is None:
        return "every rate tried"
    if high is None:
        return f"{low:.4g} or more"
    return f"{high:.4g} or less" if low is None else f"{low:.4g} to {high:.4g}"


def main(true_rate: float = 0.25, noise: float = 0.02, out: Path | None = None) -> dict:
    if not RATES[0] < true_rate < RATES[-1] or noise <= 0:
        raise SystemExit(f"use a rate between {RATES[0]:g} and {RATES[-1]:g} and positive noise")
    results, curves = {}, {}
    print(f"True rate {true_rate:g}, {STEPS} readings per experiment, noise {noise:g}\n")
    print("experiment | seed | best rate | rates that fit equally well | true rate among them")
    for name in EXPERIMENTS:
        truth = predict(name, true_rate)[:, 0]
        np.testing.assert_allclose(truth, scalar_reference(name, true_rate), atol=1e-9, rtol=0)
        candidates = predict(name, RATES)
        rows = []
        for seed in SEEDS:
            readings = truth + noise * np.random.default_rng(seed).standard_normal(STEPS)
            loss = np.sum((candidates - readings[:, None]) ** 2, axis=0)
            interval = equally_good(loss, noise)
            flat = float(np.ptp(loss)) < 1e-12
            best = None if flat else float(RATES[np.argmin(loss)])
            rows.append({"seed": seed, "best": best, "interval": interval})
            shown = "undefined" if best is None else f"{best:.4g}"
            at_truth = np.sum((truth - readings) ** 2)
            inside = at_truth - min(at_truth, loss.min()) <= 3.84 * noise**2
            print(
                f"{name:<10} | {seed:4d} | {shown:>9} | {describe(interval):<27} | "
                f"{'yes' if inside else 'NO'}"
            )
            curves[name, seed] = np.sqrt(loss / STEPS)
        results[name] = rows
        if name == "settled":
            assert all(row["best"] is None for row in rows), "a settled tank must be uninformative"

    time = np.arange(1, STEPS + 1)
    sensitivity = LEVEL * time * np.exp(-true_rate * time)
    error = noise / np.sqrt(np.sum(sensitivity**2))
    results["transient_standard_error"] = float(error)
    print(f"\nClosed-form standard error of the rate, transient experiment: {error:.2g}")

    results["coverage"] = {name: coverage(name, true_rate, noise) for name in EXPERIMENTS}
    print(
        "Share of 2000 repeated experiments whose interval holds the true rate: "
        + ", ".join(f"{name} {share:.1%}" for name, share in results["coverage"].items())
    )
    print(
        "About one interval in twenty misses it, and one experiment cannot tell you which.\n"
        "A seed gives the same noise to all experiments, so their misses tend to coincide.\n"
    )

    # Two rates that the settled data cannot tell apart, used on the pulses.
    pair = (true_rate / 5, true_rate * 5)
    settled, pulses = predict("settled", pair), predict("pulses", pair)
    truth = predict("pulses", true_rate)
    assert np.array_equal(settled[:, 0], settled[:, 1])
    misses = np.sqrt(np.mean((pulses - truth) ** 2, axis=0))
    results["pulse_rmse_of_equal_fits"] = misses.tolist()
    print(
        f"Rates {pair[0]:g} and {pair[1]:g} fit the settled data identically. On the pulses they "
        f"miss the truth by {misses[0]:.3f} and {misses[1]:.3f}."
    )
    print("More readings of a settled tank would not help. A different input does.")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        header = ",".join(["rate"] + [f"rmse_{name}_seed{seed}" for name, seed in curves])
        table = np.column_stack([RATES, *curves.values()])
        path = out / "07_identifiability.csv"
        np.savetxt(path, table, delimiter=",", header=header, comments="")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--true-rate", type=float, default=0.25)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--out", type=Path, default=None, help="write 07_identifiability.csv here")
    args = parser.parse_args()
    main(args.true_rate, args.noise, args.out)
