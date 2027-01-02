"""Lesson 8 — Do trained residence times improve predictions on new data?

    pulse ──> [tank, rate a?] ──┐
         └──> [tank, rate b?] ──┴──> ridge readout ──> prediction

Equation. The readout is solved exactly for every pair of rates, so training only searches
the rates:

    minimize over (a, b):   min over (w, c) of  |y - H(a, b) w - c|^2 + alpha * |w|^2

Two targets, each fitted on its own, with noisy labels:

    mixture    0.6 and 0.4 times two hidden tanks with rates 0.8 and 0.12
    shift      the input three samples earlier, which no pair of tanks can produce

Five models see the same training episodes:

    guess        two tanks, rates fixed at 0.5 and 0.1
    trained      the same two tanks, rates trained from that guess
    eight_fixed  eight tanks with rates spread from 0.02 to 2, nothing trained but the readout
    eight_taps   the current input and the seven samples before it
    exact        the process that made the data, nothing fitted: its error is the noise

Reference. The data come from a scalar recurrence written here. ``exact`` must reach the noise.

Starts. The search for the rates runs from 20 starting points. A model with the wrong structure can
have several best fits, and a search that starts in the wrong place stops in a poor one.

Rule, fixed before the run (``library-trained-v2``). A model improves on another if its
test error is at least 5 % lower and the 95 % bootstrap interval of the paired difference
between episodes excludes zero, in all three data sets.

Try this. Run with ``--seeds 1 --noise 0.2``. Predict what happens to the width of the intervals
and to the advantage of training. Then run with ``--seeds 31 --starts 3`` and with
``--seeds 31 --starts 20``, and compare the errors of ``shift``.

Negative control. ``shift``. Training returns two rates and their intervals here too. They describe
no tank, because that process has none.

What this does not show. ``mixture`` was made with two tanks, so the trained model has the right
structure by construction. Real processes do not promise that. An interval assumes that the
model is right and that errors are independent. It does not test either.

Run:  python 08_train_dynamics.py [--seeds 41 42 43] [--noise 0.02] [--starts 20] [--out DIRECTORY]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from birn import lab  # noqa: E402

SEEDS, NOISE, ALPHA, STARTS = (41, 42, 43), 0.02, 1e-3, 20
TRUE_RATES, TRUE_WEIGHTS, LAG = (0.8, 0.12), (0.6, 0.4), 3
GUESS = (0.5, 0.1)
EPISODES = {"train": 6, "validation": 4, "test": 20}
LEVELS, HOLD = 24, 4


def hidden_tank(sequence, rate: float) -> np.ndarray:
    """Scalar recurrence, independent of the library."""
    state, history = 0.0, []
    for u in sequence:
        state += (1.0 - math.exp(-rate)) * (u - state)
        history.append(state)
    return np.array(history)


def make_data(target: str, seed: int, noise: float) -> lab.Dataset:
    """Your own data enter the same way: lists of inputs and targets, one entry per episode."""
    generator = np.random.Generator(np.random.PCG64(seed))
    count = sum(EPISODES.values())
    inputs = np.repeat(generator.uniform(size=(count, LEVELS)), HOLD, axis=1)
    errors = noise * generator.standard_normal(inputs.shape)
    truth = []
    for u in inputs:
        if target == "mixture":
            tanks = [hidden_tank(u, rate) for rate in TRUE_RATES]
            truth.append(TRUE_WEIGHTS[0] * tanks[0] + TRUE_WEIGHTS[1] * tanks[1])
        else:
            truth.append(np.concatenate([np.zeros(LAG), u[:-LAG]]))
    splits, first = {}, 0
    for name, size in EPISODES.items():
        chosen = range(first, first + size)
        splits[name] = lab.Split.from_arrays(
            [{"pulse": inputs[i]} for i in chosen],
            [(truth[i] + errors[i])[:, None] for i in chosen],
            target_names=[target],
            ids=[str(i) for i in chosen],
        )
        first += size
    return lab.Dataset(f"{target}-{seed}", **splits, metadata={"seed": seed, "noise": noise})


def graph(nodes: dict, outputs: list[str], trainable=()) -> lab.Spec:
    """Units that all read the input. The ``exact`` mixture adds one connection of its own."""
    edges = [{"from": "input.pulse", "to": f"{name}.in"} for name in nodes if name != "blend"]
    if "blend" in nodes:
        edges += [{"from": f"t{i}.out", "to": f"blend.in{i + 1}"} for i in range(2)]
    return lab.from_dict(
        {
            "schema_version": 1,
            "mode": "signal",
            "inputs": {"pulse": {"width": 1}},
            "nodes": nodes,
            "edges": edges,
            "outputs": {"features": outputs},
            "trainable": list(trainable),
        }
    )


def tanks(rates, train: bool = False) -> lab.Spec:
    nodes = {f"t{i}": {"kind": "tank", "params": {"rate": float(r)}} for i, r in enumerate(rates)}
    entries = [{"path": f"nodes.{name}.params.rate", "transform": "softplus"} for name in nodes]
    return graph(nodes, [f"{name}.out" for name in nodes], entries if train else ())


def delays(lags) -> dict:
    return {f"d{k}": {"kind": "delay", "params": {"lag": k, "padding": 0.0}} for k in lags}


def models(target: str, starts: int) -> dict[str, lab.Case]:
    if target == "mixture":
        blend = {"blend": {"kind": "mix", "params": {"weights": list(TRUE_WEIGHTS)}}}
        exact = graph(tanks(TRUE_RATES).to_dict()["nodes"] | blend, ["blend.out"])
    else:
        exact = graph(delays([LAG]), [f"d{LAG}.out"])
    taps = graph(delays(range(1, 8)), ["input.pulse"] + [f"d{k}.out" for k in range(1, 8)])
    return {
        "guess": lab.Case(tanks(GUESS), alpha=ALPHA),
        "trained": lab.Case(
            tanks(GUESS, train=True), alpha=ALPHA, training=lab.Training(starts=starts)
        ),
        "eight_fixed": lab.Case(tanks(np.geomspace(0.02, 2.0, 8)), alpha=ALPHA),
        "eight_taps": lab.Case(taps, alpha=ALPHA),
        "exact": lab.Case(exact, method="none"),
    }


def judge(comparison: lab.Comparison, case: str, reference: str, target: str) -> dict:
    """Relative change of the mean episode error, and a paired bootstrap interval."""
    paired = comparison.paired(case, reference, "rmse", target)
    differences = np.array(paired["differences"])
    base = np.mean(
        [
            row["value"]
            for row in comparison.episodes
            if (row["case"], row["split"]) == (reference, "test")
        ]
    )
    draws = np.random.default_rng(0).integers(len(differences), size=(2000, len(differences)))
    low, high = np.percentile(differences[draws].mean(axis=1), [2.5, 97.5])
    change = float(differences.mean() / base)
    return {
        "change": change,
        "low": float(low),
        "high": float(high),
        "better": bool(change <= -0.05 and high < 0),
    }


def main(seeds=SEEDS, noise: float = NOISE, starts: int = STARTS, out: Path | None = None) -> dict:
    results: dict = {"scores": {}, "estimates": {}, "verdicts": {}, "warnings": {}}
    pairs = [("trained", "guess"), ("trained", "eight_fixed"), ("trained", "eight_taps")]
    for target in ("mixture", "shift"):
        scores, judged = {}, {pair: [] for pair in pairs}
        print(f"=== {target}: RMSE on {EPISODES['test']} new episodes, noise {noise:g}")
        for seed in seeds:
            data = make_data(target, seed, noise)
            comparison = lab.compare(models(target, starts), data=data, metrics=["rmse"])
            failed = [row["case"] for row in comparison.rows if row["status"] != "ok"]
            assert not failed, f"these models did not run: {failed}"
            for row in comparison.rows:
                scores.setdefault(row["case"], []).append(row["scores"]["test"][f"{target} rmse"])
            trained = next(row for row in comparison.rows if row["case"] == "trained")
            results["estimates"][target, seed] = trained["estimates"]
            warnings = [note for note in trained["notes"] if "local optima" in note]
            results["warnings"][target, seed] = warnings
            for pair in pairs:
                judged[pair].append(judge(comparison, *pair, target))
            if out is not None:
                comparison.export(out / f"08_{target}_{seed}", overwrite=True)
        sizes = {
            row["case"]: (row["fitted_parameters"], row["state_size"]) for row in comparison.rows
        }
        print(f"{'model':<12} fitted  stored  " + "  ".join(f"data {s}" for s in seeds))
        for case, values in scores.items():
            row = "  ".join(f"{value:7.4f}" for value in values)
            print(f"{case:<12} {sizes[case][0]:>6}  {sizes[case][1]:>6}  {row}")
        for (case, reference), records in judged.items():
            changes = ", ".join(f"{record['change']:+.0%}" for record in records)
            verdict = "improves" if all(record["better"] for record in records) else "no"
            print(f"{case} against {reference}: {changes} -> {verdict}")
            results["verdicts"][target, reference] = (verdict == "improves", records)
        print("trained rates, slow then fast, with 95 % intervals:")
        for seed in seeds:
            # The two tanks are interchangeable, so they are sorted before reading them.
            ranked = sorted(results["estimates"][target, seed], key=lambda e: e["value"])
            print(f"  data {seed}: " + " | ".join(_interval(record) for record in ranked))
        for seed in seeds:
            for warning in results["warnings"][target, seed]:
                print(f"  data {seed}, warning: {warning}")
        results["scores"][target] = scores
        print()
        floor = np.array(scores["exact"])
        assert np.all(np.abs(floor / noise - 1) < 0.1), "the exact model must reach the noise"
    print(f"Hidden rates of the mixture: {min(TRUE_RATES):g} and {max(TRUE_RATES):g}.")
    print(
        "The shift has no hidden tank. Rates that agree between data sets and have narrow\n"
        "intervals can still describe nothing but the best imitation."
    )
    return results


def _interval(record: dict) -> str:
    low = "no limit" if record["low"] is None else f"{record['low']:.3g}"
    high = "no limit" if record["high"] is None else f"{record['high']:.3g}"
    return f"{record['value']:.3g} ({low} to {high})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--noise", type=float, default=NOISE)
    parser.add_argument("--starts", type=int, default=STARTS)
    parser.add_argument("--out", type=Path, default=None, help="export the comparisons here")
    args = parser.parse_args()
    main(args.seeds, args.noise, args.starts, args.out)
