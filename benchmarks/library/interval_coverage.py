"""How often do the intervals of trained parameters contain the truth?

    python benchmarks/library/interval_coverage.py [--repeats 1000]

Simulated repeats with known rates and independent errors, the conditions that the intervals
assume. Nominal level 95 %. Two models: one tank read directly, and two tanks with a ridge readout.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn import lab  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def filtered(u, rate):
    state, history = 0.0, []
    for value in u:
        state += (1.0 - math.exp(-rate)) * (value - state)
        history.append(state)
    return np.array(history)


def trainable(*names):
    return [{"path": f"nodes.{name}.params.rate", "transform": "softplus"} for name in names]


def main(repeats: int) -> dict[str, float]:
    generator = np.random.default_rng(2027)
    u = np.repeat(generator.uniform(size=24), 4)
    one = lab.example("two_tanks").to_dict()
    del one["nodes"]["slow"]
    one |= {"edges": one["edges"][:1], "outputs": {"y": ["fast.out"]}}
    one = lab.from_dict(one).replace("trainable", trainable("fast"))
    two = lab.example("two_tanks").replace("trainable", trainable("fast", "slow"))
    cases = {
        "one tank, noise known": (one, [0.25], "none", 0.05),
        "one tank, noise estimated": (one, [0.25], "none", None),
        "two tanks with readout, slow": (two, [0.1, 1.2], "ridge", None),
    }
    shares = {}
    for name, (spec, rates, method, known) in cases.items():
        weights = [1.0] if len(rates) == 1 else [0.4, 0.6]
        truth = sum(w * filtered(u, r) for w, r in zip(weights, rates, strict=True))
        noise = 0.05 if len(rates) == 1 else 0.01
        hits = np.zeros(len(rates))
        for _ in range(repeats):
            y = truth + noise * generator.standard_normal(len(u))
            split = lab.Split.from_arrays([{"pulse": u}], [y[:, None]], target_names=["y"])
            training = lab.Training(starts=1, noise=known)
            model = lab.fit(spec, train=split, method=method, alpha=1e-6, training=training)
            ranked = sorted(model.estimates, key=lambda e: e["value"])
            for k, (record, rate) in enumerate(zip(ranked, rates, strict=True)):
                low = record["low"] if record["low"] is not None else -math.inf
                high = record["high"] if record["high"] is not None else math.inf
                hits[k] += low <= rate <= high
        if len(rates) == 1:
            shares[name] = hits[0] / repeats
        else:
            shares[name] = hits[0] / repeats
            shares[name.replace("slow", "fast")] = hits[1] / repeats
    for name, share in shares.items():
        print(f"{name:<32} {share:.1%} of {repeats}")
    return shares


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=1000)
    result = main(parser.parse_args().repeats)
    folder = REPO / "artifacts" / "library"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "interval_coverage.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
