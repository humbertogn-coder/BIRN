"""Lesson 5 — What changes when one of two parallel tanks becomes a cascade?

    before   pulse ─┬─> fast (rate 1)                after   pulse ─┬─> fast (rate 1)
                    └─> slow (rate 1/4)                             └─> slow: 4 tanks, tau = 4

Equation. Both versions of ``slow`` hold material for 4 time units on average. One tank
releases it as exp(-t/4); four tanks in series release it as a delayed hump (lesson 4).

Reference. The single tank is checked against a scalar recurrence and the cascade against the
pulse response built from the Erlang step formula.

Try this. In ``edit`` below, set ``stages`` to 1. The cascade then is the tank it replaced and
the two columns must agree.

Negative control. Rebuilding the graph without changing it gives an equal spec and the same
numbers, so any difference comes from the edit.

What this does not show. The change of shape is a property of the graph. Whether it helps a
prediction depends on the data and must be tested against simple controls (lesson 6).

Run:  python 05_edit_graph.py [--stages 4] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn import lab  # noqa: E402

PULSE = {"pulse": [1.0, 1.0] + [0.0] * 14}


def edit(original: lab.Spec, stages: int) -> lab.Spec:
    """Structural edits work on a dictionary. The original spec is never modified."""
    mapping = original.to_dict()
    mapping["nodes"]["slow"] = {
        "kind": "cascade",
        "params": {"stages": stages, "tau": 4.0},
        "initial": [0.0] * stages,
    }
    return lab.from_dict(mapping)


def erlang_step(t: float, stages: int, tau: float = 4.0) -> float:
    x = stages * max(t, 0.0) / tau
    return 1.0 - math.exp(-x) * sum(x**m / math.factorial(m) for m in range(stages))


def main(stages: int = 4, out: Path | None = None) -> dict[str, np.ndarray]:
    original = lab.example("two_tanks")
    edited = edit(original, stages)
    assert original == lab.example("two_tanks"), "an edit must not touch the original"

    runs = {
        name: lab.run(spec, inputs=PULSE, dt=1.0)
        for name, spec in (("before", original), ("after", edited))
    }
    for name, spec in (("before", original), ("after", edited)):
        print(f"--- {name} ---\n{spec.describe()}\n")
    print(edited.to_mermaid())

    before, after = (run.outputs["memory"] for run in runs.values())
    np.testing.assert_array_equal(before[:, 0], after[:, 0])  # the fast tank was not edited
    level, recurrence = 0.0, []
    for u in PULSE["pulse"]:
        level += (1.0 - math.exp(-0.25)) * (u - level)
        recurrence.append(level)
    np.testing.assert_allclose(before[:, 1], recurrence, atol=1e-9, rtol=0)
    # A pulse of length 2 is a step at t = 0 minus a step at t = 2.
    hump = [erlang_step(t, stages) - erlang_step(t - 2.0, stages) for t in range(1, 17)]
    np.testing.assert_allclose(after[:, 1], hump, atol=1e-9, rtol=0)

    print("interval end | slow before | slow after")
    for j in range(8):
        print(f"{j + 1:12d} | {before[j, 1]:11.6f} | {after[j, 1]:.6f}")
    peaks = [int(np.argmax(column)) + 1 for column in (before[:, 1], after[:, 1])]
    print(f"Peak at the end of interval {peaks[0]} before and {peaks[1]} after the edit.")
    print(f"Stored states: {original.state_size()} before, {edited.state_size()} after.")

    copy = lab.run(lab.from_dict(original.to_dict()), inputs=PULSE, dt=1.0)
    np.testing.assert_array_equal(copy.outputs["memory"], before)
    print("Negative control: an unedited copy gives identical numbers.")

    try:
        original.replace("nodes.slwo.params.rate", 1.0)
    except lab.SpecError as error:
        print(f"A misspelled path is refused:\n{error}")

    if out is not None:
        for name, run in runs.items():
            run.export(out / f"05_{name}", overwrite=True)
    return {"before": before, "after": after}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="export both runs here")
    args = parser.parse_args()
    main(args.stages, args.out)
