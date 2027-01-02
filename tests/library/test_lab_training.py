"""Trained graph parameters: known answers, independent profiles, warnings and bookkeeping."""

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_distribution

from birn import lab
from birn.lab import estimate
from tolerances import FD_STEP, GRADIENT_ATOL, GRADIENT_RTOL

RATE = {"path": "nodes.tank.params.rate", "transform": "softplus"}


def graph(nodes, edges, outputs, trainable):
    return lab.from_dict(
        {
            "schema_version": 1,
            "mode": "signal",
            "inputs": {"u": {"width": 1}},
            "nodes": nodes,
            "edges": [{"from": a, "to": b} for a, b in edges],
            "outputs": outputs,
            "trainable": trainable,
        }
    )


def tank(start, rate=0.5, entry=RATE):
    nodes = {"tank": {"kind": "tank", "params": {"rate": rate}, "initial": [start]}}
    return graph(nodes, [("input.u", "tank.in")], {"y": ["tank.out"]}, [entry])


def bank(first=0.5, second=0.1):
    spec = lab.example("two_tanks")
    spec = spec.replace("nodes.fast.params.rate", first).replace("nodes.slow.params.rate", second)
    entries = [
        {"path": f"nodes.{name}.params.rate", "transform": "softplus"} for name in ("fast", "slow")
    ]
    return spec.replace("trainable", entries)


def filtered(u, rate, state=0.0):
    """Scalar recurrence, independent of the library."""
    history = []
    for value in u:
        state += (1.0 - math.exp(-rate)) * (value - state)
        history.append(state)
    return np.array(history)


def split_of(inputs, targets, **options):
    columns = [np.asarray(y, dtype=float).reshape(len(y), -1) for y in targets]
    names = [f"y{k}" for k in range(columns[0].shape[1])]
    key = options.pop("key", "u")
    return lab.Split.from_arrays([{key: u} for u in inputs], columns, target_names=names, **options)


# ------------------------------------------------------------- against the search of lesson 7
@pytest.mark.parametrize("true_rate", [0.25, 5.0])
def test_intervals_match_the_exhaustive_search_of_lesson_seven(lesson, true_rate):
    module = lesson("07_identifiability")
    noise = 0.02
    for name, (u, start) in module.EXPERIMENTS.items():
        truth = module.predict(name, true_rate)[:, 0]
        for seed in module.SEEDS:
            readings = truth + noise * np.random.default_rng(seed).standard_normal(len(u))
            loss = np.sum((module.predict(name, module.RATES) - readings[:, None]) ** 2, axis=0)
            expected = module.equally_good(loss, noise)
            model = lab.fit(
                tank(start),
                train=split_of([u], [readings]),
                method="none",
                training=lab.Training(noise=noise),
            )
            (record,) = model.estimates
            for limit, reference in zip((record["low"], record["high"]), expected, strict=True):
                # The grid of the lesson advances in steps of 0.64 %.
                assert limit is reference is None or limit == pytest.approx(reference, rel=0.01)


def test_an_undetermined_rate_is_never_presented_as_a_measurement():
    u = np.full(48, 0.5)
    settled = lab.fit(
        tank(0.5), train=split_of([u], [u]), method="none", training=lab.Training(noise=0.02)
    )
    assert settled.estimates[0]["status"] == "not determined"
    assert settled.estimates[0]["value"] == pytest.approx(0.5)  # it stays where it started
    assert "NOT FIXED BY THE DATA: every value tried" in settled.summary()
    noise = 0.02 * np.random.default_rng(23).standard_normal(48)
    fast = lab.fit(
        tank(0.0),
        train=split_of([u], [filtered(u, 5.0) + noise]),
        method="none",
        training=lab.Training(noise=0.02),
    )
    assert fast.estimates[0]["status"] == "lower limit only"
    assert "NOT FIXED BY THE DATA: 2.749 or more" in fast.summary()


def test_coverage_of_the_intervals():
    u = np.tile([1.0] * 4 + [0.0] * 4, 6)
    truth, generator = filtered(u, 0.25), np.random.default_rng(5)
    hits = {"known": 0, "estimated": 0}
    for _ in range(200):
        data = split_of([u], [truth + 0.05 * generator.standard_normal(48)])
        for name, noise in (("known", 0.05), ("estimated", None)):
            training = lab.Training(starts=1, noise=noise)
            (record,) = lab.fit(tank(0.0), train=data, method="none", training=training).estimates
            hits[name] += record["low"] <= 0.25 <= record["high"]
    for count in hits.values():  # 95 % nominal; four binomial standard errors are 6 points
        assert 0.89 <= count / 200 <= 1.0


# ------------------------------------------------------------------------------ known answers
def test_exchangeable_rates_and_mixture_are_recovered():
    data = lab.dataset("pulse_memory")
    mixed = [lab.Split.from_arrays(
        [e.inputs for e in s.inputs],
        [v[:, [1]] for v in s.targets.values],
        target_names=["mixed"],
        masks=[m[:, [1]] for m in s.targets.masks],
    ) for s in (data.train, data.test)]  # fmt: skip
    spec = bank()
    model = lab.fit(spec, train=mixed[0], alpha=1e-6, training=lab.Training())
    rates = np.array([e["value"] for e in model.estimates])
    order = np.argsort(rates)  # the two tanks may swap roles: sort before comparing
    np.testing.assert_allclose(rates[order], [0.25, 1.0], rtol=1e-6)
    weights = (model.arrays["weight"] / model.arrays["scale"])[order, 0]
    np.testing.assert_allclose(weights, [0.3, 0.7], rtol=1e-6)
    scores = lab.evaluate(model.predict(mixed[1].inputs), mixed[1].targets, ["rmse"])
    assert scores.rows[0]["value"] < 1e-8
    assert spec == bank() and model.spec != spec  # the original graph is untouched
    ends = [sorted(run["end"]) for run in model.report["training"]["starts"]]
    np.testing.assert_allclose(ends, [[0.25, 1.0]] * 20, rtol=1e-6)
    assert "20 of 20 usable starts reached this fit" in model.summary()


def test_cascade_saturation_and_mixer_are_recovered_together():
    nodes = {
        "line": {"kind": "cascade", "params": {"stages": 3, "tau": 5.0}},
        "soft": {"kind": "batch_map", "params": {"kappa": 2.0}},
        "mix": {"kind": "mix", "params": {"weights": [0.7, 0.3]}},
    }
    edges = [("input.u", "line.in"), ("line.out", "soft.in"), ("soft.out", "mix.in1")]
    edges.append(("input.u", "mix.in2"))
    truth = graph(nodes, edges, {"y": ["mix.out"]}, [])
    generator = np.random.default_rng(3)
    # Two lengths and unequal intervals: episodes are grouped internally.
    inputs = [np.repeat(generator.uniform(size=n), 4) for n in (12, 12, 9)]
    lengths = np.where(np.arange(48) % 3 == 0, 0.5, 1.5)
    episodes = [lab.Episode(str(i), {"u": u}, lengths[: len(u)]) for i, u in enumerate(inputs)]
    answers = [lab.run(truth, inputs=e.inputs, dt=e.dt).outputs["y"] for e in episodes]
    data = split_of(inputs, answers)
    data = lab.Split(tuple(episodes), data.targets)
    start = (
        truth.replace("nodes.line.params.tau", 2.0)
        .replace("nodes.soft.params.kappa", 0.5)
        .replace("nodes.mix.params.weights", [0.5, 0.5])
        .replace(
            "trainable",
            [
                {"path": "nodes.line.params.tau", "transform": "bounded", "bounds": [0.5, 20.0]},
                {"path": "nodes.soft.params.kappa", "transform": "softplus"},
                {"path": "nodes.mix.params.weights", "transform": "softmax"},
            ],
        )
    )
    model = lab.fit(start, train=data, method="none", training=lab.Training(starts=5))
    values = [e["value"] for e in model.estimates]
    np.testing.assert_allclose(values, [5.0, 2.0, 0.7, 0.3], rtol=1e-5)
    assert [e["status"] for e in model.estimates[2:]] == ["interval not computed"] * 2
    assert sum(model.spec.resolved()["nodes"]["mix"]["params"]["weights"]) == pytest.approx(1.0)


def test_the_order_and_length_of_episodes_do_not_matter():
    generator = np.random.default_rng(6)
    inputs = [generator.uniform(size=n) for n in (30, 18, 30, 24)]
    targets = [filtered(u, 0.3) + 0.01 * generator.standard_normal(len(u)) for u in inputs]
    estimates = []
    for order in ([0, 1, 2, 3], [3, 2, 0, 1]):
        data = split_of([inputs[i] for i in order], [targets[i] for i in order])
        model = lab.fit(tank(0.0), train=data, method="none", training=lab.Training())
        estimates.append([model.estimates[0][key] for key in ("value", "low", "high")])
    np.testing.assert_allclose(estimates[0], estimates[1], rtol=1e-5)
    # One recurrence per episode, minimized by SciPy.
    pairs = list(zip(inputs, targets, strict=True))
    loss = minimize_scalar(
        lambda r: sum(np.sum((filtered(u, r) - y) ** 2) for u, y in pairs),
        bounds=(0.1, 1.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert estimates[0][0] == pytest.approx(loss.x, rel=1e-5)


def test_profile_limits_of_a_two_tank_bank_against_an_independent_calculation():
    """NumPy ridge, scalar recurrence and SciPy minimization; nothing from the library."""
    generator, alpha = np.random.default_rng(8), 1e-3
    u = np.repeat(generator.uniform(size=40), 4)
    y = 0.6 * filtered(u, 0.9) + 0.4 * filtered(u, 0.12) + 0.02 * generator.standard_normal(160)
    model = lab.fit(
        bank(), train=split_of([u], [y], key="pulse"), alpha=alpha, training=lab.Training()
    )
    fast, slow = sorted(model.estimates, key=lambda e: -e["value"])
    variance = np.var(y)

    def loss(rate_a, rate_b):
        h = np.column_stack([filtered(u, rate_a), filtered(u, rate_b)])
        z = (h - h.mean(0)) / np.sqrt(h.var(0) + 1e-12)
        w = np.linalg.solve(z.T @ z + alpha * np.eye(2), z.T @ (y - y.mean()))
        return (np.sum((y - y.mean() - z @ w) ** 2) + alpha * w @ w) / variance

    best = loss(fast["value"], slow["value"])
    assert best == pytest.approx(model.report["training"]["loss"], rel=1e-9)
    threshold = f_distribution.ppf(0.95, 1, 160 - 3 - 2) * best / (160 - 3 - 2)
    for held, other in ((fast, slow), (slow, fast)):
        window = np.log([other["value"] / 3, other["value"] * 3])
        for side in ("low", "high"):
            value = held[side]
            inner = minimize_scalar(
                lambda t, value=value: loss(value, math.exp(t)),
                bounds=window, method="bounded", options={"xatol": 1e-9},
            )  # fmt: skip
            assert inner.fun - best == pytest.approx(threshold, rel=1e-2)


def test_local_optima_are_found_and_announced(lesson):
    """Two tanks imitating a pure shift have two local optima (found with library-trained-v1)."""
    module = lesson("08_train_dynamics")
    data = module.make_data("shift", 31, 0.02)
    spec = module.tanks(module.GUESS, train=True)
    few, many = (
        lab.fit(spec, train=data.train, training=lab.Training(starts=n, confidence=None))
        for n in (3, 20)
    )
    losses = [model.report["training"]["loss"] for model in (few, many)]
    assert losses[1] < 0.5 * losses[0]  # three starts stop in the worse one, in agreement
    assert few.report["training"]["starts_in_agreement"] == 3
    assert many.report["training"]["starts_in_agreement"] < 20
    assert any("several local optima" in note for note in many.report["notes"])


def test_gradients_of_the_training_loss():
    data = lab.dataset("pulse_memory").train
    spec = bank()
    allowed = ((0, 1), (0, 1))
    problem = estimate._problem(estimate.structure_key(spec), estimate._slots(spec), allowed, True)
    arrays = estimate._prepare(spec, data.inputs[:3], lab.Split(
        data.inputs[:3],
        type(data.targets)(
            data.targets.ids[:3], data.targets.values[:3], data.targets.masks[:3],
            data.targets.names, data.targets.units,
        ),
    ).targets, np.ones(2), 1e-3)  # fmt: skip
    point = jnp.array([0.3, -1.2])
    gradient = jax.grad(problem.loss)(point, arrays)
    for k in range(2):
        step = jnp.zeros(2).at[k].set(FD_STEP)
        difference = problem.loss(point + step, arrays) - problem.loss(point - step, arrays)
        np.testing.assert_allclose(
            gradient[k], difference / (2 * FD_STEP), rtol=10 * GRADIENT_RTOL, atol=GRADIENT_ATOL
        )


# ------------------------------------------------------------------------ honest bookkeeping
def test_validation_labels_do_not_reach_a_fit_with_one_alpha():
    data = lab.dataset("pulse_memory")
    moved = lab.Split.from_arrays(
        [e.inputs for e in data.validation.inputs],
        [v + 5.0 for v in data.validation.targets.values],
        target_names=data.validation.targets.names,
    )
    training = lab.Training(starts=2, confidence=None)
    fits = [
        lab.fit(bank(), train=data.train, validation=v, training=training, seed=3)
        for v in (data.validation, moved)
    ]
    assert fits[0].spec == fits[1].spec
    np.testing.assert_array_equal(fits[0].arrays["weight"], fits[1].arrays["weight"])
    assert any("not requested" in note for note in fits[0].report["notes"])
    assert not any("seed" in note for note in fits[0].report["notes"])


def test_masked_labels_are_never_used():
    u = np.tile([1.0, 1.0, 0.0, 0.0], 12)
    y = filtered(u, 0.4) + 0.01 * np.random.default_rng(1).standard_normal(48)
    mask = np.arange(48) % 5 != 0
    hidden = np.where(mask, y, np.nan)
    options = {"method": "none", "training": lab.Training()}
    masked = lab.fit(tank(0.0), train=split_of([u], [hidden], masks=[mask[:, None]]), **options)
    changed = np.where(mask, y, 1e6)
    again = lab.fit(tank(0.0), train=split_of([u], [changed], masks=[mask[:, None]]), **options)
    assert masked.estimates == again.estimates
    assert masked.report["train_rows"] == mask.sum()


def test_a_value_at_its_bound_is_flagged():
    u = np.tile([1.0] * 4 + [0.0] * 4, 6)
    y = filtered(u, 0.9) + 0.01 * np.random.default_rng(1).standard_normal(48)
    entry = RATE | {"transform": "bounded", "bounds": [0.05, 0.4], "init": 0.2}
    model = lab.fit(
        tank(0.0, 0.2, entry), train=split_of([u], [y]), method="none", training=lab.Training()
    )
    assert model.estimates[0]["high"] is None
    assert any("upper bound 0.4" in note for note in model.report["notes"])


def test_a_weight_that_the_readout_can_absorb_has_no_upper_limit():
    nodes = {"mix": {"kind": "mix", "params": {"weights": [0.5]}}}
    entry = {"path": "nodes.mix.params.weights", "transform": "identity"}
    spec = graph(nodes, [("input.u", "mix.in1")], {"y": ["mix.out"]}, [entry])
    u = np.random.default_rng(0).uniform(size=30)
    y = 2.0 * u + 0.1 * np.random.default_rng(1).standard_normal(30)
    model = lab.fit(spec, train=split_of([u], [y]), training=lab.Training())
    (record,) = model.estimates
    # Any positive weight fits equally well because the readout rescales it. Zero does not.
    assert record["status"] == "lower limit only" and 0 <= record["low"] < 0.01 * record["value"]


def test_trained_model_round_trip_and_comparison(tmp_path):
    data = lab.dataset("pulse_memory")
    training = lab.Training(starts=2)
    model = lab.fit(bank(), train=data.train, validation=data.validation, training=training)
    loaded = lab.load_model(model.export(tmp_path / "trained"))
    assert loaded.estimates == model.estimates and loaded.summary() == model.summary()
    for a, b in zip(
        loaded.predict(data.test.inputs).values, model.predict(data.test.inputs).values, strict=True
    ):
        np.testing.assert_array_equal(a, b)
    cases = {
        "fixed": lab.Case(bank()),
        "trained": lab.Case(bank(), training=training),
        "nothing_to_train": lab.Case(lab.example("two_tanks"), training=training),
    }
    result = lab.compare(cases, data=data, metrics=["rmse"])
    fixed, trained, empty = result.rows
    assert (fixed["graph_parameters_fitted"], trained["graph_parameters_fitted"]) == (0, 2)
    assert trained["fitted_parameters"] == fixed["fitted_parameters"] + 2
    assert trained["estimates"] == model.estimates
    assert empty["status"] == "failed" and "'trainable' field" in empty["message"]
    result.export(tmp_path / "comparison")


def test_alpha_is_still_chosen_by_validation_when_training():
    data = lab.dataset("pulse_memory")
    training = lab.Training(starts=1, confidence=None)
    grid = [1e-6, 1e3]
    model = lab.fit(
        bank(), train=data.train, validation=data.validation, alpha=grid, training=training
    )
    single = [
        lab.fit(bank(), train=data.train, validation=data.validation, alpha=a, training=training)
        for a in grid
    ]
    means = [np.mean(list(m.report["validation_rmse"].values())) for m in single]
    assert model.alpha == grid[int(np.argmin(means))]
    assert model.spec == single[int(np.argmin(means))].spec


def test_training_problems_are_explained():
    u = np.linspace(0.0, 1.0, 10)
    data = split_of([u], [u])
    with pytest.raises(lab.LabError, match="'trainable' field"):
        lab.fit(tank(0.0).replace("trainable", []), train=data, training=lab.Training())
    with pytest.raises(lab.LabError, match="no graph to train"):
        lab.fit(None, train=data, method="mean", training=lab.Training())
    with pytest.raises(lab.LabError, match="2 values for 1 targets"):
        lab.fit(tank(0.0), train=data, method="none", training=lab.Training(noise=[1.0, 1.0]))
    for bad in ({"starts": 0}, {"max_steps": 1.5}, {"confidence": 1.0}, {"noise": -1.0}):
        with pytest.raises(lab.LabError, match="Training"):
            lab.Training(**bad)
    few = split_of([u[:3]], [u[:3]])
    model = lab.fit(tank(0.0), train=few, training=lab.Training(starts=1))
    assert any("no intervals: 3 rows for 3" in note for note in model.report["notes"])
    nodes = {"mix": {"kind": "mix", "params": {"weights": [1e308]}}}
    entry = {"path": "nodes.mix.params.weights", "transform": "identity"}
    huge = graph(nodes, [("input.u", "mix.in1")], {"y": ["mix.out"]}, [entry])
    with pytest.raises(lab.LabError, match="from every start"):
        lab.fit(huge, train=split_of([u * 100], [u]), method="none", training=lab.Training())


def test_training_refuses_float32():
    code = (
        "from birn import lab\n"
        "d = lab.dataset('pulse_memory')\n"
        "s = lab.example('two_tanks').replace('trainable',"
        " [{'path': 'nodes.slow.params.rate', 'transform': 'softplus'}])\n"
        "try:\n    lab.fit(s, train=d.train, training=lab.Training())\n"
        "except lab.LabError as error:\n    assert 'float64' in str(error)\n"
        "else:\n    raise SystemExit('accepted')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
