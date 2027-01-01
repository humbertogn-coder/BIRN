"""Schema, validation messages, editing and hashing. No simulation here."""

import json
import pickle

import numpy as np
import pytest

from birn import lab


def signal(**changes):
    return lab.example_mapping("two_tanks") | changes


def physical(**changes):
    return lab.example_mapping("exchange_pair") | changes


def only_issue(mapping):
    report = lab.validate(mapping)
    assert not report.ok and len(report.issues) == 1, report.summary()
    return report.issues[0]


def test_every_bundled_example_is_valid_except_the_ones_named_invalid():
    for name in lab.examples():
        assert lab.validate(lab.example_mapping(name)).ok is not name.startswith("invalid_"), name


def test_negative_volume_is_explained():
    issue = only_issue(lab.example_mapping("invalid_negative_volume"))
    assert issue.path == "nodes.left.volume"
    assert issue.value == -1.0
    assert "> 0" in issue.expected
    with pytest.raises(lab.SpecError, match=r"nodes\.left\.volume: got -1\.0"):
        lab.example("invalid_negative_volume")


def test_specs_are_immutable_and_copies_are_independent():
    spec = lab.example("two_tanks")
    before = spec.hash
    spec.to_dict()["nodes"]["slow"]["params"]["rate"] = 99.0
    spec.resolved()["nodes"]["slow"]["params"]["rate"] = 99.0
    edited = spec.replace("nodes.slow.params.rate", 1.0)
    assert edited != spec and spec.hash == before == lab.example("two_tanks").hash
    assert edited.to_dict()["nodes"]["slow"]["params"]["rate"] == 1.0
    with pytest.raises(AttributeError, match="immutable"):
        spec.hash = "x"
    assert pickle.loads(pickle.dumps(spec)) == spec


def test_equality_ignores_key_order_and_number_type_but_not_list_order():
    mapping = lab.example_mapping("two_tanks")
    shuffled = {key: mapping[key] for key in reversed(mapping)}
    shuffled["nodes"] = dict(reversed(mapping["nodes"].items()))
    shuffled["nodes"]["fast"] = {"params": {"rate": np.float64(1)}, "kind": "tank"}
    assert lab.from_dict(shuffled) == lab.from_dict(mapping)
    swapped = signal(outputs={"memory": ["slow.out", "fast.out"]})
    assert lab.from_dict(swapped) != lab.from_dict(mapping)


def test_json_round_trip_and_overwrite_protection(tmp_path):
    for name in ("two_tanks", "exchange_pair", "reacting_cstr", "taps_and_tanks"):
        spec = lab.example(name)
        path = spec.save(tmp_path / f"{name}.json")
        assert lab.load(path) == spec
        assert lab.from_dict(spec.to_dict()) == spec == lab.from_dict(spec.resolved())
        with pytest.raises(FileExistsError):
            spec.save(path)


@pytest.mark.parametrize(
    "text, message",
    [
        ('{"mode": "signal", "mode": "physical"}', "each key once"),
        ('{"schema_version": NaN}', "finite"),
        ("{", "valid JSON"),
    ],
)
def test_json_reader_is_strict(tmp_path, text, message):
    path = tmp_path / "bad.json"
    path.write_text(text)
    with pytest.raises(lab.SpecError, match=message):
        lab.load(path)


def test_replace_reports_the_wrong_step_and_suggests():
    spec = lab.example("two_tanks")
    with pytest.raises(lab.SpecError, match="Did you mean 'slow'"):
        spec.replace("nodes.slwo.params.rate", 1.0)
    with pytest.raises(lab.SpecError, match="Did you mean 'rate'"):
        spec.replace("nodes.slow.params.rat", 1.0)
    with pytest.raises(lab.SpecError, match="single value"):
        spec.replace("nodes.slow.params.rate.x", 1.0)
    with pytest.raises(lab.SpecError, match="not JSON-compatible"):
        spec.replace("nodes.slow.params.rate", object())
    with pytest.raises(lab.SpecError, match="a path such as"):
        spec.replace("nodes..rate", 1.0)
    pair = lab.example("exchange_pair")
    assert pair.replace("nodes.right.k[0]", 0.2).resolved()["nodes"]["right"]["k"] == [0.2]
    with pytest.raises(lab.SpecError, match="existing field"):
        pair.replace("nodes.right.k[1]", 0.2)
    # Optional fields that were left out can be set through their default.
    short = signal(nodes={"fast": {"kind": "tank", "params": {"rate": 1.0}}})
    short |= {"edges": short["edges"][:1], "outputs": {"m": ["fast.out"]}}
    edited = lab.from_dict(short).replace("nodes.fast.initial", [0.5])
    assert edited.resolved()["nodes"]["fast"]["initial"] == [0.5]


EDGES = lab.example_mapping("two_tanks")["edges"]
TANK = {"kind": "tank", "params": {"rate": 1.0}}


@pytest.mark.parametrize(
    "mapping, path, text",
    [
        (signal(schema_version=2), "schema_version", "only supported version"),
        (signal(mode="chemical"), "mode", "signal"),
        (signal(extra=1), "extra", "no such field"),
        (signal(units={"time": "fortnight"}), "units.time", "one of"),
        (signal(edges=[*EDGES, EDGES[0]]), "edges[2].to", "one source per input port"),
        (signal(edges=[EDGES[0], {"from": "input.pulse", "to": "slw.in"}]), "edges[1].to", "slow"),
        (
            signal(edges=[EDGES[0], {"from": "input.puls", "to": "slow.in"}]),
            "edges[1].from",
            "puls",
        ),
        (signal(edges=[EDGES[0], {"from": "fast.out", "to": "slow.inlet"}]), "edges[1].to", "port"),
        (signal(edges=EDGES[:1]), "nodes.slow", "not connected"),
        (signal(outputs={"memory": ["fast.out", "gone.out"]}), "outputs.memory[1]", "existing"),
        (signal(outputs={"memory": ["fast.out", "fast.out"]}), "outputs.memory[1]", "once"),
        (signal(outputs={}), "outputs", "at least one"),
        (signal(inputs={"pulse": {"width": 0}}), "inputs.pulse.width", ">= 1"),
        (
            signal(nodes={"fast": TANK, "slow": TANK, "input": TANK}),
            "nodes.input",
            "reserved",
        ),
        (
            signal(nodes={"fast": TANK, "slow": TANK | {"initial": [0, 0]}}),
            "nodes.slow",
            "length 1",
        ),
        (signal(nodes={"fast": TANK, "slow": {"kind": "tnk"}}), "nodes.slow.kind", "tank"),
        (
            signal(nodes={"fast": TANK, "slow": {"kind": "tank", "params": {"rate": np.nan}}}),
            "nodes.slow.params.rate",
            "finite",
        ),
        (
            signal(nodes={"fast": TANK, "slow": {"kind": "tank", "params": {"rate": True}}}),
            "nodes.slow.params.rate",
            "finite",
        ),
        (
            physical(units={"time": "min", "volume": "L", "amount": "mol"}),
            "units",
            "only supported",
        ),
        (physical(species=["A", "A"]), "species[1]", "unique"),
        (physical(outputs={"x": ["left.Z"]}), "outputs.x[0]", "left.A"),
    ],
)
def test_invalid_architectures_point_to_the_field(mapping, path, text):
    report = lab.validate(mapping)
    assert not report.ok
    found = [issue for issue in report.issues if issue.path.startswith(path)]
    assert found, report.summary()
    assert any(text in str(issue) for issue in found), report.summary()


def edit(**fields):
    mapping = physical()
    for path, value in fields.items():
        keys = path.split("__")
        target = mapping
        for key in keys[:-1]:
            target = target[int(key) if key.isdigit() else key]
        target[keys[-1]] = value
    return mapping


@pytest.mark.parametrize(
    "mapping, path",
    [
        (edit(nodes__left__initial_c=[-1.0, 0.0]), "nodes.left.initial_c[0]"),
        (edit(nodes__left__initial_c=[1.0]), "nodes.left.initial_c"),
        (edit(nodes__left__k=[-0.1]), "nodes.left.k[0]"),
        (edit(nodes__left__kind="batch", nodes__left__feed={}), "nodes.left.feed"),
        (edit(nodes__left__kind="cstr"), "nodes.left.feed"),
        (edit(nodes__left__kind="tank"), "nodes.left.kind"),
        (edit(edges__0__conductance=[0.4, -0.4]), "edges[0].conductance[1]"),
        (edit(edges__0__to="nowhere"), "edges[0].to"),
        (edit(edges__0__to="left"), "edges[0]"),
        (edit(edges__0__kind="pumped"), "edges[0].kind"),
        (edit(reactions__0__products={"C": 1}), "reactions[0].products.C"),
        (edit(reactions__0__products={"A": 1}), "reactions[0]"),
        (edit(reactions__0__products={"B": 0.5}), "reactions[0].products.B"),
    ],
)
def test_invalid_physical_fields(mapping, path):
    report = lab.validate(mapping)
    assert path in [issue.path for issue in report.issues], report.summary()


def test_a_passive_pair_is_entered_once_but_opposite_directed_edges_are_distinct():
    forward = {"kind": "passive", "from": "left", "to": "right", "conductance": [1, 1]}
    backward = forward | {"from": "right", "to": "left"}
    assert "once" in str(only_issue(physical(edges=[forward, backward])))
    directed = [edge | {"kind": "directed"} for edge in (forward, backward)]
    assert lab.validate(physical(edges=directed)).ok


def test_signal_loops_are_rejected_with_the_cycle():
    edges = [{"from": "fast.out", "to": "slow.in"}, {"from": "slow.out", "to": "fast.in"}]
    issue = only_issue(signal(edges=edges))
    assert issue.value in ("fast -> slow -> fast", "slow -> fast -> slow")
    assert "not supported" in issue.fix


def test_all_problems_are_reported_together():
    mapping = edit(nodes__left__volume=0, nodes__right__k=[-1.0], outputs={"x": ["left.Q"]})
    assert len(lab.validate(mapping).issues) == 3


def test_trainable_entries_are_checked_and_declared_only():
    def entry(**fields):
        return signal(trainable=[{"path": "nodes.slow.params.rate"} | fields])

    spec = lab.from_dict(entry(transform="bounded", bounds=[0.01, 2.0], init=0.5))
    assert "no method of this release fits it" in spec.describe()
    for bad in (
        entry(transform="exp"),
        entry(transform="bounded", bounds=[2.0, 0.1]),
        entry(transform="bounded", bounds=[0.3, 1.0]),  # 0.25 is outside
        entry(transform="softplus", init=0.0),
        entry(transform="softplus", path="nodes.slow.params.rat"),
        entry(transform="softplus", path="nodes.slow.initial"),
        physical(trainable=[{"path": "nodes.left.k[0]", "transform": "softplus"}]),  # structural 0
        physical(trainable=[{"path": "nodes.left.volume", "transform": "softplus"}]),
    ):
        assert not lab.validate(bad).ok


def test_arbitrary_garbage_never_escapes_as_another_exception():
    """Replace every node of the JSON tree by values of the wrong type."""

    def variants(value):
        yield from ([], {}, "x", -1, 1.5, None, True, [["a"]], {"a": {"b": []}})
        if isinstance(value, dict):
            for key, item in value.items():
                for variant in variants(item):
                    yield value | {key: variant}
                yield {k: v for k, v in value.items() if k != key}
        elif isinstance(value, list):
            for i, item in enumerate(value):
                for variant in variants(item):
                    yield [*value[:i], variant, *value[i + 1 :]]

    for name in ("exact_reference", "reacting_cstr", "exchange_pair"):
        mapping = lab.example_mapping(name)
        mapping["trainable"] = [{"path": "nodes.blend.params.weights", "transform": "softmax"}]
        count = 0
        for variant in variants(mapping):
            report = lab.validate(variant)
            assert report.ok or report.issues
            count += 1
        assert count > 200


def test_describe_and_mermaid_mention_every_part():
    spec = lab.example("exact_reference")
    text, graph = spec.describe(), spec.to_mermaid()
    for name in ("fast", "slow", "lag3", "blend"):
        assert f"node {name}:" in text and f"n_{name}[" in graph
    assert "mix(weights=[0.7, 0.3]) <- fast.out, slow.out" in text
    assert "total state size: 5" in text
    pair = lab.example("exchange_pair").describe()
    assert "n(0)=[1, 0] mol" in pair and "no bulk liquid" in pair


def test_serial_tanks_carry_a_warning_about_the_held_input():
    mapping = signal(edges=[EDGES[0], {"from": "fast.out", "to": "slow.in"}])
    assert any("not a continuous series" in note for note in lab.from_dict(mapping).notes())
    assert lab.example("two_tanks").notes() == []


def test_catalogue_lists_a_test_file_for_every_kind():
    records = lab.catalogue()
    assert {r["kind"] for r in records if r["mode"] == "signal"} == {
        "tank", "cascade", "delay", "batch_map", "concat", "mix"
    }  # fmt: skip
    assert all(r["tests"] and r["domain"] and r["solver"] for r in records)


def test_resolved_is_strict_json():
    for name in lab.examples():
        if not name.startswith("invalid_"):
            json.dumps(lab.example(name).resolved(), allow_nan=False)
