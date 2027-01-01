"""Lesson 6 — Can one pair of tanks predict two different targets?

    pulse ──> [fast, slow] ──> readout 1 ──> delayed[j] = u[j-3]
                          └──> readout 2 ──> mixed[j]   = 0.7 fast + 0.3 slow

Equation. The tanks are fixed. Only the readout is learned, one ridge regression per target:

    minimize  sum (y - H w - b)^2 + alpha * |w|^2        (H standardized on training rows)

Reference. Both targets have an exact solution with nothing to fit: a three-step delay, and a
mixer with weights 0.7 and 0.3. Those two controls must reach round-off.

Try this. Run with ``--slow-rate 0.5``. The tanks no longer match the ones that produced
``mixed``. Predict which of the two errors of ``two_tanks`` changes most.

Negative controls. The training mean and the current input alone. Neither has any memory.

What this does not show. ``mixed`` was made with these same two tanks, so their success on it
is built in. The fixture tests the workflow. It cannot rank architectures.

Run:  python 06_fit_memory.py [--slow-rate 0.25] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn import lab  # noqa: E402

ALPHA = 1e-3


def main(slow_rate: float = 0.25, out: Path | None = None) -> lab.Comparison:
    data = lab.dataset("pulse_memory", seed=17)  # 20 training, 6 validation, 6 test episodes
    tanks = lab.example("two_tanks").replace("nodes.slow.params.rate", slow_rate)

    model = lab.fit(tanks, train=data.train, validation=data.validation, alpha=ALPHA)
    predictions = model.predict(data.test.inputs)  # inputs only: no labels are passed
    print(model.summary())
    print("\nTwo tanks on the test episodes:")
    print(lab.evaluate(predictions, data.test.targets, ["mae", "rmse", "nrmse"]).summary())

    cases = {
        "mean": lab.Case(None, method="mean"),
        "current_input": lab.Case(lab.example("current_input"), alpha=ALPHA),
        "taps_0_to_3": lab.Case(lab.example("taps"), alpha=ALPHA),
        "two_tanks": lab.Case(tanks, alpha=ALPHA),
        "taps_and_tanks": lab.Case(lab.example("taps_and_tanks"), alpha=ALPHA),
        "exact_reference": lab.Case(lab.example("exact_reference"), method="none"),
    }
    comparison = lab.compare(cases, data=data, metrics=["rmse"])
    print(f"\n{comparison.summary('test')}")
    exact = next(row for row in comparison.rows if row["case"] == "exact_reference")
    assert max(exact["scores"]["test"].values()) <= 1e-12, "the exact controls must be exact"

    paired = comparison.paired("taps_0_to_3", "two_tanks", "rmse", "delayed")
    print(
        f"\nOn 'delayed', stored input samples beat the tanks in {paired['lower_in']} of "
        f"{len(paired['episodes'])} test episodes: a tank mixes the past, a delay keeps it."
    )

    with tempfile.TemporaryDirectory() as scratch:
        folder = (out or Path(scratch)) / "06_model"
        model.export(folder, predictions=predictions, targets=data.test.targets, overwrite=True)
        again = lab.load_model(folder).predict(data.test.inputs)
        for a, b in zip(again.values, predictions.values, strict=True):
            np.testing.assert_array_equal(a, b)
    print("The exported two-output model was reloaded and gives identical predictions.")
    if out is not None:
        comparison.export(out / "06_comparison", overwrite=True)
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slow-rate", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=None, help="export model and comparison here")
    args = parser.parse_args()
    main(args.slow_rate, args.out)
