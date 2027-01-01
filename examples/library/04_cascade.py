"""Lesson 4 — Can a chain of tanks deliver a sharp pulse?

        u(t) ──> [1] ──> [2] ──> ... ──> [N] ──> y(t)        total mean residence time tau

Equation. N identical tanks in series share tau, so each has rate N / tau. From rest, the
outlet answers a unit step with

    y(t) = 1 - exp(-N t / tau) * sum_{m=0}^{N-1} (N t / tau)^m / m!

A short pulse leaves with mean time tau and variance tau^2 / N. More tanks give a sharper
pulse at the same mean. Only a pure delay has zero spread.

Reference. The formula above, evaluated with ``math``, and the exact delay as a control.

Try this. Run with ``--stages 1 64``. Predict the spread of the second row before looking.

Negative control. The delay line has the same mean time and no mixing. It is a different
unit with a different name: a finite cascade approaches plug flow and never equals it.

What this does not show. These tanks are signal blocks. Nothing here balances moles or models
axial dispersion, and a sharper pulse is not by itself a better predictor.

Run:  python 04_cascade.py [--stages 1 4 16] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn import lab  # noqa: E402

TAU, DT, STEPS = 4.0, 0.05, 1600


def graph(kind: str, **params) -> lab.Spec:
    return lab.from_dict(
        {
            "schema_version": 1,
            "mode": "signal",
            "inputs": {"u": {"width": 1}},
            "nodes": {"line": {"kind": kind, "params": params}},
            "edges": [{"from": "input.u", "to": "line.in"}],
            "outputs": {"y": ["line.out"]},
        }
    )


def step_formula(t: float, stages: int) -> float:
    x = stages * t / TAU
    return 1.0 - math.exp(-x) * sum(x**m / math.factorial(m) for m in range(stages))


def pulse_moments(time: np.ndarray, response: np.ndarray, held: bool) -> tuple[float, float]:
    """Mean and variance of the travel time.

    The pulse enters around t = DT / 2. A tank output is an instantaneous value at the end of
    an interval. A delay output is an input sample, held over the interval, so its centre lies
    DT / 2 earlier.
    """
    share = response / response.sum()
    centre = time - DT / 2 if held else time
    mean = float(share @ centre)
    return mean - DT / 2, float(share @ (centre - mean) ** 2)


def main(stages=(1, 4, 16), out: Path | None = None) -> dict[str, dict[str, float]]:
    pulse = np.zeros(STEPS)
    pulse[0] = 1.0
    lines = {f"{n} tank{'s' * (n > 1)}": graph("cascade", stages=n, tau=TAU) for n in stages}
    lines["exact delay"] = graph("delay", lag=round(TAU / DT), padding=0.0)

    table, curves = {}, []
    print("line        | states | mean | variance | tau^2/N | largest share in one interval")
    for (name, spec), n in zip(lines.items(), [*stages, math.inf], strict=True):
        impulse = lab.run(spec, inputs={"u": pulse}, dt=DT)
        step = lab.run(spec, inputs={"u": np.ones(STEPS)}, dt=DT)
        response = impulse.outputs["y"][:, 0]
        mean, variance = pulse_moments(impulse.time, response, held=n == math.inf)
        if n < math.inf:
            expected = np.array([step_formula(t, n) for t in step.time])
            np.testing.assert_allclose(step.outputs["y"][:, 0], expected, atol=1e-9, rtol=1e-7)
            # Holding the input for DT shifts the sampled moments by terms of order DT^2.
            np.testing.assert_allclose([mean, variance], [TAU, TAU**2 / n], rtol=5e-3)
        else:
            assert np.flatnonzero(response).tolist() == [round(TAU / DT)] and response.max() == 1.0
        print(
            f"{name:<11} | {spec.state_size():6d} | {mean:4.2f} | {variance:8.4f} | "
            f"{TAU**2 / n:7.4f} | {response.max():.3f}"
        )
        table[name] = {"mean": mean, "variance": variance, "peak_share": float(response.max())}
        curves += [response, step.outputs["y"][:, 0]]
    print("The delay entered at interval 1 and left whole, TAU later. The tanks spread it.")

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        header = ",".join(
            ["time_end"]
            + [f"{name.replace(' ', '_')}_{k}" for name in lines for k in ("pulse", "step")]
        )
        columns = np.column_stack([impulse.time, *curves])
        np.savetxt(out / "04_cascade.csv", columns, delimiter=",", header=header, comments="")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--out", type=Path, default=None, help="write 04_cascade.csv here")
    args = parser.parse_args()
    main(args.stages, args.out)
