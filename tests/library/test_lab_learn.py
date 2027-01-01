"""Readouts, masks, leakage, controls, comparisons and the model round trip."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from birn import lab

ROUNDOFF = 1e-12


@pytest.fixture(scope="module")
def data():
    return lab.dataset("pulse_memory", seed=17)


@pytest.fixture(scope="module")
def tanks(data):
    return lab.fit(lab.example("two_tanks"), train=data.train, validation=data.validation)


def test_fixture_matches_the_frozen_protocol(data):
    config = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/library/library_pulse_v1.json").read_text()
    )
    assert data.metadata["input_sha256"] == config["data"]["input_sha256"]
    ids = [split.targets.ids for split in (data.train, data.validation, data.test)]
    assert [len(i) for i in ids] == [20, 6, 6] and ids[2] == tuple(str(i) for i in range(26, 32))
    u = np.asarray(data.test.inputs[0].inputs["pulse"])
    assert u.shape == (96,) and np.all(u.reshape(24, 4) == u.reshape(24, 4)[:, :1])
    target, mask = data.test.targets.values[0], data.test.targets.masks[0]
    np.testing.assert_array_equal(target[3:, 0], u[:-3])
    assert not mask[:3].any() and mask[3:].all()
    other = lab.dataset("pulse_memory", seed=18)
    assert other.metadata["input_sha256"] != data.metadata["input_sha256"]


def test_two_exact_controls_reach_roundoff_without_fitting(data):
    model = lab.fit(lab.example("exact_reference"), train=data.train, method="none")
    assert model.report["fitted_parameters"] == 0
    scores = lab.evaluate(model.predict(data.test.inputs), data.test.targets, ["rmse"])
    assert scores.value("rmse", "delayed") <= ROUNDOFF
    assert scores.value("rmse", "mixed") <= ROUNDOFF


def test_ridge_matches_an_independent_normal_equation(data, tanks):
    alpha = 1e-3
    x = np.concatenate([tanks.features(e)[3:] for e in data.train.inputs])
    y = np.concatenate([v[3:] for v in data.train.targets.values])
    z = (x - x.mean(0)) / x.std(0)
    weight = np.linalg.solve(z.T @ z + alpha * np.eye(2), z.T @ (y - y.mean(0)))
    np.testing.assert_allclose(tanks.arrays["weight"], weight, rtol=1e-8)
    np.testing.assert_allclose(tanks.arrays["bias"], y.mean(0), rtol=1e-12)
    # Physical-unit coefficients approach the generating 0.7 and 0.3; ridge shrinks them a little.
    recovered = tanks.arrays["weight"][:, 1] / tanks.arrays["scale"][:, 1]
    np.testing.assert_allclose(recovered, [0.7, 0.3], atol=1e-4)
    assert tanks.feature_names == ("memory[fast.out]", "memory[slow.out]")


def test_changing_validation_or_test_labels_does_not_change_a_fixed_alpha_fit(data, tanks):
    noisy = lab.Split.from_arrays(
        [e.inputs for e in data.validation.inputs],
        [v + 100.0 for v in data.validation.targets.values],
        target_names=("delayed", "mixed"),
    )
    again = lab.fit(lab.example("two_tanks"), train=data.train, validation=noisy)
    for name, value in tanks.arrays.items():
        np.testing.assert_array_equal(value, again.arrays[name])
    assert any("did not influence" in note for note in tanks.report["notes"])


def test_alpha_is_chosen_by_validation_and_ties_go_to_the_smaller_value(data):
    spec = lab.example("two_tanks")
    grid = [1.0, 1e-6, 1e4]
    model = lab.fit(spec, train=data.train, validation=data.validation, alpha=grid)
    means = {}
    for alpha in grid:
        one = lab.fit(spec, train=data.train, validation=data.validation, alpha=alpha)
        means[alpha] = np.mean(list(one.report["validation_rmse"].values()))
    assert model.alpha == min(means, key=means.get) and model.report["alpha_trials"] == 3
    flat = lab.Split.from_arrays(
        [{"pulse": np.zeros(5)}], [np.zeros((5, 1))], target_names=["y"], ids=["a"]
    )
    tie = lab.fit(spec, train=flat, validation=flat, alpha=[1.0, 0.1])
    assert tie.alpha == 0.1
    with pytest.raises(lab.LabError, match="validation split"):
        lab.fit(spec, train=data.train, alpha=grid)


def test_seed_is_declared_ineffective(data):
    model = lab.fit(lab.example("two_tanks"), train=data.train, seed=17)
    assert "note: seed 17 has no effect" in model.summary()


def test_masks_may_differ_between_targets(data):
    spec = lab.example("taps")
    masks = []
    for i, value in enumerate(data.train.targets.values):
        mask = np.ones(value.shape, bool)
        mask[:3] = False
        mask[i % 7 :: 2, 1] = False
        masks.append(mask)
    values = [np.where(m, v, np.nan) for m, v in zip(masks, data.train.targets.values, strict=True)]
    inputs = [e.inputs for e in data.train.inputs]
    names = ("delayed", "mixed")
    joint = lab.fit(
        spec, train=lab.Split.from_arrays(inputs, values, target_names=names, masks=masks)
    )
    for column, name in enumerate(names):
        alone = lab.fit(
            spec,
            train=lab.Split.from_arrays(
                inputs,
                [v[:, [column]] for v in values],
                target_names=[name],
                masks=[m[:, [column]] for m in masks],
            ),
        )
        np.testing.assert_allclose(
            joint.arrays["weight"][:, column], alone.arrays["weight"][:, 0], rtol=1e-12
        )


def test_selectors_give_each_target_its_own_features(data):
    spec = lab.example("taps_and_tanks")
    select = {"delayed": ["taps"], "mixed": ["memory"]}
    model = lab.fit(spec, train=data.train, select=select)
    assert model.report["fitted_parameters"] == 4 + 2 + 2
    assert np.all(model.arrays["weight"][:2, 0] == 0) and np.all(model.arrays["weight"][2:, 1] == 0)
    alone = lab.fit(lab.example("two_tanks"), train=data.train)
    np.testing.assert_allclose(model.arrays["weight"][:2, 1], alone.arrays["weight"][:, 1])
    with pytest.raises(lab.LabError, match="Did you mean 'taps'"):
        lab.fit(spec, train=data.train, select={"delayed": ["tap"]})


def test_episodes_do_not_share_state(data, tanks):
    together = tanks.predict(data.test.inputs).values
    backwards = tanks.predict(data.test.inputs[::-1]).values[::-1]
    alone = [tanks.predict([episode]).values[0] for episode in data.test.inputs]
    for a, b, c in zip(together, backwards, alone, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


def test_predictions_are_causal(data, tanks):
    episode = data.test.inputs[0]
    u = np.array(episode.inputs["pulse"])
    u[50:] = 7.0
    changed = tanks.predict([lab.Episode("x", {"pulse": u})]).values[0]
    np.testing.assert_array_equal(changed[:50], tanks.predict([episode]).values[0][:50])


def test_two_output_model_round_trip(data, tanks, tmp_path):
    expected = tanks.predict(data.test.inputs)
    folder = tanks.export(tmp_path / "m", predictions=expected, targets=data.test.targets)
    loaded = lab.load_model(folder)
    for a, b in zip(loaded.predict(data.test.inputs).values, expected.values, strict=True):
        np.testing.assert_array_equal(a, b)
    assert loaded.summary() == tanks.summary()
    with (folder / "outputs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 * 96 and rows[0]["episode"] == "26" and rows[95]["time"] == "96.0"
    assert float(rows[10]["prediction[mixed]"]) == expected.values[0][10, 1]
    assert rows[2]["scored[mixed]"] == "0.0" and rows[3]["scored[mixed]"] == "1.0"
    with pytest.raises(FileExistsError):
        tanks.export(tmp_path / "m")


def test_mean_and_none_models_round_trip(data, tmp_path):
    mean = lab.fit(None, train=data.train, method="mean")
    exact = lab.fit(lab.example("exact_reference"), train=data.train, method="none")
    for name, model in (("mean", mean), ("exact", exact)):
        loaded = lab.load_model(model.export(tmp_path / name))
        np.testing.assert_array_equal(
            loaded.predict(data.test.inputs).values[0], model.predict(data.test.inputs).values[0]
        )


def test_damaged_models_are_refused(tanks, tmp_path):
    def damaged(name, change):
        folder = tanks.export(tmp_path / name)
        model = json.loads((folder / "model.json").read_text())
        change(folder, model)
        (folder / "model.json").write_text(json.dumps(model))
        return folder

    def flip_byte(folder, model):
        blob = bytearray((folder / "parameters.npz").read_bytes())
        blob[len(blob) // 2] ^= 1
        (folder / "parameters.npz").write_bytes(blob)

    def edit_graph(folder, model):
        model["spec"]["nodes"]["slow"]["params"]["rate"] = 0.3

    cases = {
        "hash": (flip_byte, "does not match the hash"),
        "graph": (edit_graph, "does not match its hash"),
        "schema": (lambda f, m: m.update(model_schema=9), "model schema 9"),
        "targets": (lambda f, m: m.update(targets=["only"]), "does not have shape"),
        "features": (lambda f, m: m.update(features=["a", "b"]), "feature names"),
    }
    for name, (change, message) in cases.items():
        with pytest.raises(lab.LabError, match=message):
            lab.load_model(damaged(name, change))
    with pytest.raises(lab.LabError, match="readable exported model"):
        lab.load_model(tmp_path / "missing")


def small(values, **options):
    return lab.Split.from_arrays([{"u": np.zeros(len(values))}], [values], **options)


def test_metrics_against_hand_values():
    split = small([[1.0], [2.0], [3.0]], target_names=["y"], units=["mV"])
    guess = lab.fit(None, train=small([[0.0]], target_names=["y"]), method="mean")
    scores = lab.evaluate(guess.predict(split.inputs), split.targets, ["mae", "rmse", "nrmse"])
    assert scores.value("mae", "y") == 2.0
    assert scores.value("rmse", "y") == pytest.approx(math.sqrt(14 / 3))
    assert scores.value("nrmse", "y") == pytest.approx(math.sqrt(14 / 3) / math.sqrt(2 / 3))
    assert "y: mae 2 mV, n=3" in scores.summary()


def test_constant_targets_give_null_nrmse_and_empty_scores_are_refused():
    constant = small([[2.0], [2.0]], target_names=["y"])
    model = lab.fit(None, train=constant, method="mean")
    scores = lab.evaluate(model.predict(constant.inputs), constant.targets, ["nrmse"])
    assert scores.rows[0]["value"] is None and "constant" in scores.rows[0]["note"]
    empty = small([[2.0]], target_names=["y"], masks=[np.zeros((1, 1), bool)])
    with pytest.raises(lab.LabError, match="no scored entry"):
        lab.evaluate(model.predict(empty.inputs), empty.targets)
    with pytest.raises(lab.LabError, match="no training row"):
        lab.fit(None, train=empty, method="mean")


def test_bad_learning_arguments(data):
    spec = lab.example("two_tanks")
    with pytest.raises(lab.LabError, match="one split only"):
        lab.Dataset("x", data.train, data.train, data.test)
    with pytest.raises(lab.LabError, match="signal graph"):
        lab.fit(lab.example("exchange_pair"), train=data.train)
    with pytest.raises(lab.LabError, match="alpha must be positive"):
        lab.fit(spec, train=data.train, alpha=0.0)
    with pytest.raises(lab.LabError, match="Did you mean 'ridge'"):
        lab.fit(spec, train=data.train, method="ridg")
    with pytest.raises(lab.LabError, match="output columns"):
        lab.fit(lab.example("taps"), train=data.train, method="none")
    with pytest.raises(lab.LabError, match="finite"):
        small([[np.nan]], target_names=["y"])
    with pytest.raises(lab.LabError, match="same episodes"):
        model = lab.fit(spec, train=data.train)
        lab.evaluate(model.predict(data.test.inputs), data.train.targets)


def test_comparison_accounts_for_every_attempt(data, tmp_path):
    broken = lab.example_mapping("two_tanks")
    broken["nodes"]["slow"]["params"]["rate"] = -0.25
    cases = {
        "mean": lab.Case(None, method="mean"),
        "taps": lab.example("taps"),
        "tanks": lab.Case(lab.example("two_tanks"), alpha=[1e-6, 1.0]),
        "invalid": lab.Case(broken),
        "wrong_inputs": lab.Case(lab.example("exchange_pair")),
    }
    result = lab.compare(cases, data=data, seeds=[11, 23], metrics=["rmse"])
    assert len(result.rows) == 10 and "10 attempted, 6 successful" in result.summary()
    status = {row["case"]: (row["status"], row["code"]) for row in result.rows}
    assert status["invalid"] == ("invalid", "invalid_spec")
    assert status["wrong_inputs"] == ("failed", "error")
    bad = [row for row in result.rows if row["status"] != "ok"]
    assert all(row["scores"] is None and row["message"] for row in bad)
    assert "nodes.slow.params.rate" in bad[0]["message"]
    good = {row["case"]: row for row in result.rows if row["status"] == "ok"}
    assert good["taps"]["scores"]["test"]["delayed rmse"] < 1e-5
    assert good["tanks"]["scores"]["test"]["delayed rmse"] > 0.1  # tanks cannot hold a pure delay
    paired = result.paired("taps", "mean", "rmse", "delayed")
    assert paired["lower_in"] == len(paired["episodes"]) == 6
    folder = result.export(tmp_path / "c")
    with (folder / "comparison.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10 and rows[6]["test mixed rmse"] == "" and rows[6]["status"] == "invalid"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["split_ids"]["test"] == [str(i) for i in range(26, 32)]
