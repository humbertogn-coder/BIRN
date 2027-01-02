"""Signal graphs: independent references, edits, causality and edge cases."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import lab
from birn.lab.signal import _compile, compile_signal, structure_key
from tolerances import (
    FD_STEP,
    GRADIENT_ATOL,
    GRADIENT_RTOL,
    PLANT_EXACT_ATOL,
    PLANT_EXACT_RTOL,
)

PULSE = [1.0, 1.0, 0.0, 0.0]


def graph(nodes, edges, outputs, width=1):
    return lab.from_dict(
        {
            "schema_version": 1,
            "mode": "signal",
            "inputs": {"u": {"width": width}},
            "nodes": nodes,
            "edges": [{"from": a, "to": b} for a, b in edges],
            "outputs": outputs,
        }
    )


def single(kind, initial=None, width=1, **params):
    node = {"kind": kind, "params": params} | ({} if initial is None else {"initial": initial})
    return graph({"unit": node}, [("input.u", "unit.in")], {"y": ["unit.out"]}, width)


def erlang_step(t, stages, tau):
    x = stages * t / tau
    return 1 - math.exp(-x) * sum(x**m / math.factorial(m) for m in range(stages))


def test_two_tanks_reproduce_lesson_one():
    run = lab.run(lab.example("two_tanks"), inputs={"pulse": PULSE}, dt=1.0)
    assert run.status == "ok" and run.outputs["memory"].shape == (4, 2)
    np.testing.assert_allclose(
        run.outputs["memory"][-1], [0.1170196443, 0.2386512185], atol=PLANT_EXACT_ATOL, rtol=0
    )
    np.testing.assert_array_equal(run.time, [1, 2, 3, 4])
    assert run.columns == {"memory": ["fast.out", "slow.out"]}


# ------------------------------------------------------------- the edits of brief section 5.3
def test_edit_equal_rates_give_equal_columns():
    spec = lab.example("two_tanks")
    edited = spec.replace("nodes.slow.params.rate", 1.0)
    out = lab.run(edited, inputs={"pulse": PULSE}, dt=1.0).outputs["memory"]
    np.testing.assert_array_equal(out[:, 0], out[:, 1])
    assert spec.resolved()["nodes"]["slow"]["params"]["rate"] == 0.25


def test_edit_third_tank_adds_one_state_and_keeps_the_others():
    mapping = lab.example_mapping("two_tanks")
    mapping["nodes"]["third"] = {"kind": "tank", "params": {"rate": 0.5}}
    mapping["edges"].append({"from": "input.pulse", "to": "third.in"})
    mapping["outputs"]["extra"] = ["third.out"]
    spec = lab.from_dict(mapping)
    assert spec.state_size() == lab.example("two_tanks").state_size() + 1
    run = lab.run(spec, inputs={"pulse": PULSE}, dt=1.0)
    base = lab.run(lab.example("two_tanks"), inputs={"pulse": PULSE}, dt=1.0)
    np.testing.assert_array_equal(run.outputs["memory"], base.outputs["memory"])
    assert run.outputs["extra"].shape == (4, 1)


def test_edit_cascade_keeps_the_mean_time_and_changes_the_spread():
    original = lab.example("two_tanks")
    mapping = original.to_dict()
    mapping["nodes"]["slow"] = {
        "kind": "cascade",
        "params": {"stages": 4, "tau": 4.0},
        "initial": [0.0] * 4,
    }
    edited = lab.from_dict(mapping)
    assert original == lab.example("two_tanks") and edited.state_size("slow") == 4
    dt, steps = 0.01, 12000
    impulse = np.zeros(steps)
    impulse[0] = 1 / dt
    means, spreads = [], []
    for spec in (original, edited):
        run = lab.run(spec, inputs={"pulse": impulse}, dt=dt)
        response, t = run.outputs["memory"][:, 1], run.time - dt / 2
        means.append(np.sum(response * t) * dt)
        spreads.append(np.sum(response * t**2) * dt - means[-1] ** 2)
    np.testing.assert_allclose(means, 4.0, rtol=2e-3)  # limited by the interval length
    np.testing.assert_allclose(spreads, [16.0, 4.0], rtol=5e-3)  # tau^2 / stages
    assert run.states["slow"].shape == (steps, 4)


def test_edit_output_order_swaps_columns_only():
    mapping = lab.example_mapping("two_tanks")
    mapping["outputs"] = {"memory": ["slow.out", "fast.out"]}
    swapped = lab.run(lab.from_dict(mapping), inputs={"pulse": PULSE}, dt=1.0)
    base = lab.run(lab.example("two_tanks"), inputs={"pulse": PULSE}, dt=1.0)
    np.testing.assert_array_equal(swapped.outputs["memory"], base.outputs["memory"][:, ::-1])
    for name in ("fast", "slow"):
        np.testing.assert_array_equal(swapped.states[name], base.states[name])


@pytest.mark.parametrize("weights", [[1.0, 0.0], [0.0, 1.0], [0.3, 0.7], [2.0, -1.0]])
def test_edit_mixer_is_the_exact_weighted_sum(weights):
    mapping = lab.example_mapping("two_tanks")
    mapping["nodes"]["blend"] = {"kind": "mix", "params": {"weights": weights}}
    mapping["edges"] += [
        {"from": "slow.out", "to": "blend.in2"},  # order of the list is irrelevant:
        {"from": "fast.out", "to": "blend.in1"},  # the port number decides
    ]
    mapping["outputs"]["blend"] = ["blend.out"]
    run = lab.run(lab.from_dict(mapping), inputs={"pulse": PULSE}, dt=1.0)
    expected = run.outputs["memory"] @ np.array(weights)
    np.testing.assert_allclose(run.outputs["blend"][:, 0], expected, atol=1e-15, rtol=0)


# ------------------------------------------------------------------- units against references
@pytest.mark.parametrize("stages, tau", [(1, 2.0), (4, 4.0), (16, 4.0)])
def test_cascade_step_response(stages, tau):
    run = lab.run(single("cascade", stages=stages, tau=tau), inputs={"u": np.ones(20)}, dt=0.5)
    expected = [erlang_step(t, stages, tau) for t in run.time]
    np.testing.assert_allclose(
        run.outputs["y"][:, 0], expected, atol=PLANT_EXACT_ATOL, rtol=PLANT_EXACT_RTOL
    )


def test_one_stage_is_a_tank_and_differs_from_a_discrete_series():
    u = np.random.default_rng(0).uniform(size=30)
    tank = lab.run(single("tank", rate=0.5), inputs={"u": u}, dt=1.0).outputs["y"]
    one = lab.run(single("cascade", stages=1, tau=2.0), inputs={"u": u}, dt=1.0).outputs["y"]
    np.testing.assert_allclose(one, tank, atol=PLANT_EXACT_ATOL)
    two = lab.run(single("cascade", stages=2, tau=4.0), inputs={"u": u}, dt=1.0).outputs["y"]
    node = {"kind": "tank", "params": {"rate": 0.5}}
    series = graph(
        {"a": node, "b": node}, [("input.u", "a.in"), ("a.out", "b.in")], {"y": ["b.out"]}
    )
    composed = lab.run(series, inputs={"u": u}, dt=1.0).outputs["y"]
    assert np.abs(composed - two).max() > 1e-2


@pytest.mark.parametrize("unit", [single("tank", rate=0.3), single("cascade", stages=3, tau=5.0)])
def test_unequal_intervals_match_equal_substeps(unit):
    lengths = np.array([0.5, 1.5, 1.0, 2.0])
    values = np.array([1.0, 0.2, 0.7, 0.0])
    counts = (lengths / 0.5).astype(int)
    fine = lab.run(unit, inputs={"u": np.repeat(values, counts)}, dt=0.5)
    coarse = lab.run(unit, inputs={"u": values}, dt=lengths)
    last = np.cumsum(counts) - 1
    np.testing.assert_allclose(
        coarse.outputs["y"], fine.outputs["y"][last], atol=PLANT_EXACT_ATOL, rtol=PLANT_EXACT_RTOL
    )
    np.testing.assert_allclose(coarse.time, fine.time[last])


@pytest.mark.parametrize("lag", [0, 1, 3, 9])
def test_delay_is_an_exact_shift_with_padding(lag):
    u = np.arange(1.0, 7.0)
    run = lab.run(single("delay", lag=lag, padding=-5.0), inputs={"u": u}, dt=1.0)
    expected = np.concatenate([np.full(lag, -5.0), u])[:6]
    np.testing.assert_array_equal(run.outputs["y"][:, 0], expected)
    if lag:
        assert run.states["unit"].shape == (6, lag)
        np.testing.assert_array_equal(run.states["unit"][:, 0], u)  # newest sample first


def test_batch_map_saturates_and_rejects_negative_input():
    unit = single("batch_map", kappa=2.0)
    u = np.array([0.0, 0.5, 10.0])
    out = lab.run(unit, inputs={"u": u}, dt=1.0).outputs["y"][:, 0]
    np.testing.assert_allclose(out, u / (1 + 2 * u), atol=1e-15)
    with pytest.raises(lab.DomainError, match=r"nodes\.unit.*nonnegative"):
        lab.run(unit, inputs={"u": [0.1, -0.1]}, dt=1.0)


def test_wide_signals_concat_and_initial_states():
    nodes = {
        "tank": {"kind": "tank", "params": {"rate": 0.0}, "initial": [3.0, 4.0]},
        "join": {"kind": "concat"},
    }
    edges = [("input.u", "tank.in"), ("tank.out", "join.in2"), ("input.u", "join.in1")]
    spec = graph(nodes, edges, {"y": ["join.out"]}, width=2)
    u = np.arange(6.0).reshape(3, 2)
    run = lab.run(spec, inputs={"u": u}, dt=1.0)
    np.testing.assert_array_equal(run.outputs["y"][:, :2], u)
    np.testing.assert_array_equal(run.outputs["y"][:, 2:], [[3.0, 4.0]] * 3)  # closed valves
    assert run.columns["y"] == [f"join.out[{i}]" for i in range(4)]
    wide = lab.run(single("cascade", width=2, stages=2, tau=1.0), inputs={"u": u}, dt=1.0)
    for channel in range(2):
        alone = lab.run(single("cascade", stages=2, tau=1.0), inputs={"u": u[:, channel]}, dt=1.0)
        np.testing.assert_allclose(wide.outputs["y"][:, [channel]], alone.outputs["y"], atol=1e-14)


def test_future_inputs_never_change_earlier_outputs():
    spec = lab.example("exact_reference")
    u = np.random.default_rng(1).uniform(size=24)
    base = lab.run(spec, inputs={"pulse": u}, dt=1.0).outputs["answers"]
    for cut in (1, 5, 23):
        changed = u.copy()
        changed[cut:] = 9.0
        out = lab.run(spec, inputs={"pulse": changed}, dt=1.0).outputs["answers"]
        np.testing.assert_array_equal(out[:cut], base[:cut])
        assert np.any(out[cut:] != base[cut:])


def test_single_interval():
    assert lab.run(lab.example("taps"), inputs={"pulse": [2.0]}, dt=3.0).outputs[
        "taps"
    ].tolist() == [[2.0, 0.0, 0.0, 0.0]]


def test_numbers_share_compiled_code_and_topology_does_not():
    spec = lab.example("two_tanks")
    assert structure_key(spec) == structure_key(spec.replace("nodes.slow.params.rate", 0.7))
    cascade = single("cascade", stages=2, tau=1.0)
    assert structure_key(cascade) == structure_key(cascade.replace("nodes.unit.params.tau", 2.0))
    assert structure_key(cascade) != structure_key(single("cascade", stages=3, tau=1.0))
    assert _compile(structure_key(spec)) is compile_signal(spec).function


def test_gradients_match_central_differences_of_the_same_map():
    mapping = lab.example_mapping("exact_reference")
    mapping["nodes"]["slow"] = {"kind": "cascade", "params": {"stages": 3, "tau": 4.0}}
    mapping["nodes"]["soft"] = {"kind": "batch_map", "params": {"kappa": 0.8}}
    mapping["nodes"]["valve"] = {"kind": "tank", "params": {"rate": 0.0}}
    mapping["edges"] += [
        {"from": "blend.out", "to": "soft.in"},
        {"from": "input.pulse", "to": "valve.in"},
    ]
    mapping["outputs"] = {"y": ["soft.out", "valve.out"], "unused": ["lag3.out"]}
    program = compile_signal(lab.from_dict(mapping))
    inputs = {"pulse": jnp.asarray(np.random.default_rng(2).uniform(size=(12, 1)))}

    def loss(params):
        return jnp.sum(program.function(params, program.initial, inputs, 1.0)[0]["y"] ** 2)

    gradient = jax.grad(loss)(program.params)
    checked = 0
    for node, entries in program.params.items():
        for key, value in entries.items():
            for index in np.ndindex(value.shape):

                def shifted(delta, node=node, key=key, index=index):
                    params = {n: dict(p) for n, p in program.params.items()}
                    params[node][key] = params[node][key].at[index].add(delta)
                    return float(loss(params))

                # A rate of exactly zero is at the edge of its domain, but the map is smooth.
                expected = (shifted(FD_STEP) - shifted(-FD_STEP)) / (2 * FD_STEP)
                np.testing.assert_allclose(
                    gradient[node][key][index], expected, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
                )
                checked += 1
    assert checked == 7
    assert float(gradient["lag3"]["padding"]) == 0.0  # zero sensitivity
    assert float(gradient["valve"]["rate"]) == 0.0  # d(z^2)/d(rate) at z = 0


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"inputs": None, "dt": 1.0}, "declared: pulse"),
        ({"inputs": {"puls": PULSE}, "dt": 1.0}, "Did you mean 'pulse'"),
        ({"inputs": {}, "dt": 1.0}, "missing"),
        ({"inputs": {"pulse": [[1.0, 2.0]]}, "dt": 1.0}, r"expected \(T, 1\) or \(T,\)"),
        ({"inputs": {"pulse": []}, "dt": 1.0}, "T >= 1"),
        ({"inputs": {"pulse": [1.0, np.nan]}, "dt": 1.0}, "NaN"),
        ({"inputs": {"pulse": PULSE}}, "need dt"),
        ({"inputs": {"pulse": PULSE}, "dt": 0.0}, "positive"),
        ({"inputs": {"pulse": PULSE}, "dt": [1.0, 1.0]}, "shape"),
        ({"inputs": {"pulse": PULSE}, "dt": 1.0, "ts": [0, 1]}, "not ts"),
    ],
)
def test_run_arguments_are_checked(arguments, message):
    with pytest.raises(lab.LabError, match=message):
        lab.run(lab.example("two_tanks"), **arguments)


def test_overflow_is_reported_as_a_failed_run():
    nodes = {"unit": {"kind": "mix", "params": {"weights": [1e308]}}}
    spec = graph(nodes, [("input.u", "unit.in1")], {"y": ["unit.out"]})
    run = lab.run(spec, inputs={"u": [1e10]}, dt=1.0)
    assert run.status == "failed" and "non-finite" in run.diagnostics["failure"]
