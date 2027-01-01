"""Physical graphs: closed forms, balances, edits and agreement with the existing core."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import birn
from birn import lab
from birn.equivalence import to_monolithic
from birn.lab.physical import to_network
from tolerances import (
    ANALYTIC_ATOL,
    ANALYTIC_RTOL,
    CONSERVATION_ATOL,
    FD_STEP,
    GRADIENT_ATOL,
    GRADIENT_RTOL,
    NEGATIVITY_ATOL,
    ROUNDOFF_INVARIANT_ATOL,
    TIGHT,
)

TIMES = np.linspace(0.0, 8.0, 17)


def assert_analytic(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=ANALYTIC_ATOL, rtol=ANALYTIC_RTOL)


def test_exchange_pair_matches_the_closed_form():
    run = lab.run(lab.example("exchange_pair"), ts=TIMES, solver=TIGHT)
    gap = np.exp(-0.4 * 1.5 * TIMES)
    assert_analytic(run.outputs["A_pair"], np.stack([1 / 3 + 2 / 3 * gap, (1 - gap) / 3], axis=1))
    assert run.diagnostics["invariant_drift"] < ROUNDOFF_INVARIANT_ATOL
    short = lab.run(lab.example("exchange_pair"), ts=[0.0, 1.0, 5.0])
    np.testing.assert_allclose(short.outputs["A_pair"][-1], [0.366525, 0.316738], atol=1e-6)


def test_cstr_washin_and_steady_state_close_the_open_balance():
    run = lab.run(lab.example("reacting_cstr"), ts=TIMES, solver=TIGHT)
    dilution, k = 0.4 / 2.0, 0.3
    steady = dilution / (dilution + k)
    assert_analytic(run.outputs["outlet"][:, 0], steady * (1 - np.exp(-(dilution + k) * TIMES)))
    # A + B behaves as an inert tracer.
    assert_analytic(run.outputs["outlet"].sum(axis=1), 1 - np.exp(-dilution * TIMES))
    assert run.diagnostics["balance_residual"] < CONSERVATION_ATOL
    assert run.diagnostics["invariant_drift"] is None  # an open vessel conserves nothing


def test_washout():
    spec = lab.example("reacting_cstr")
    spec = spec.replace("nodes.tank.feed.concentration", [0.0, 0.0])
    spec = spec.replace("nodes.tank.initial_c", [1.0, 0.0]).replace("nodes.tank.k", [0.0])
    run = lab.run(spec, ts=TIMES, solver=TIGHT)
    assert_analytic(run.outputs["outlet"][:, 0], np.exp(-0.2 * TIMES))


def test_wrapper_equals_the_existing_core():
    spec = lab.example("exchange_pair").replace("nodes.right.k[0]", 0.7)
    run = lab.run(spec, ts=TIMES, solver=TIGHT)
    network = birn.CompartmentNetwork(
        birn.ReactionNetwork.from_dicts(["A", "B"], [({"A": 1}, {"B": 1})]),
        n_compartments=2,
        volumes=[1.0, 2.0],
        passive_edges=[(0, 1)],
    )
    params = birn.NetworkParameters(
        rate_constants=jnp.array([[0.0], [0.7]]), passive_conductance=jnp.full((1, 2), 0.4)
    )
    c0 = jnp.array([[1.0, 0.0], [0.0, 0.0]])
    direct = birn.simulate(network, params, c0, TIMES, TIGHT, track_exchange=True)
    np.testing.assert_array_equal(run.states["amounts"], direct.amounts)
    assert run.states["concentrations"].shape == (17, 2, 2)


def test_equal_volume_graph_equals_one_larger_reaction_network():
    spec = lab.example("exchange_pair").replace("nodes.right.volume", 1.0)
    network, params, c0 = to_network(spec.replace("nodes.right.k[0]", 0.7))
    one, one_params = to_monolithic(network, params)
    whole = birn.simulate(one, one_params, c0.reshape(1, -1), TIMES, TIGHT)
    parts = lab.run(spec.replace("nodes.right.k[0]", 0.7), ts=TIMES, solver=TIGHT)
    np.testing.assert_allclose(
        whole.concentrations.reshape(17, 2, 2), parts.states["concentrations"], atol=1e-9
    )


def test_node_names_do_not_change_the_physics():
    """Renaming reverses the internal order of the compartments."""
    spec = lab.example("exchange_pair").replace("nodes.right.k[0]", 0.7)
    mapping = spec.to_dict()
    mapping["nodes"] = {"z_first": mapping["nodes"]["left"], "a_second": mapping["nodes"]["right"]}
    mapping["edges"][0] |= {"from": "z_first", "to": "a_second"}
    mapping["outputs"] = {"A_pair": ["z_first.A", "a_second.A"]}
    renamed = lab.run(lab.from_dict(mapping), ts=TIMES, solver=TIGHT)
    base = lab.run(spec, ts=TIMES, solver=TIGHT)
    np.testing.assert_allclose(renamed.outputs["A_pair"], base.outputs["A_pair"], atol=1e-12)


# ------------------------------------------------------------- the edits of brief section 5.3
def test_edit_directed_edge_moves_all_solute_one_way():
    mapping = lab.example_mapping("exchange_pair")
    mapping["edges"][0]["kind"] = "directed"
    run = lab.run(lab.from_dict(mapping), ts=TIMES, solver=TIGHT)
    assert_analytic(run.outputs["A_pair"][:, 0], np.exp(-0.4 * TIMES))
    moved = run.states["amounts"][0] - run.states["amounts"][-1]
    np.testing.assert_allclose(moved[0], -moved[1], atol=ROUNDOFF_INVARIANT_ATOL)


def test_edit_volume_recomputes_the_initial_inventory():
    spec = lab.example("exchange_pair").replace("nodes.left.volume", 3.0)
    run = lab.run(spec, ts=[0.0, 1.0])
    assert run.diagnostics["inventory"]["left"]["A"]["start"] == 3.0
    assert "inventory left (mol): A 3 ->" in run.summary()
    assert "n(0)=[3, 0] mol" in spec.describe()


def test_zero_conductance_and_zero_rates_freeze_the_state():
    spec = lab.example("exchange_pair").replace("edges[0].conductance", [0.0, 0.0])
    concentrations = lab.run(spec, ts=TIMES).states["concentrations"]
    np.testing.assert_array_equal(concentrations, np.broadcast_to(concentrations[0], (17, 2, 2)))


def test_catalyst_dimerization_and_inert_graphs():
    mapping = lab.example_mapping("exchange_pair")
    mapping["species"] = ["A", "B", "M"]
    mapping["reactions"] = [
        {"id": "catalysed", "reactants": {"A": 1, "M": 1}, "products": {"B": 1, "M": 1}},
        {"id": "dimer", "reactants": {"A": 2}, "products": {"B": 1}},
    ]
    mapping["nodes"] = {
        "pot": {"kind": "batch", "volume": 2.0, "initial_c": [1.0, 0.0, 0.5], "k": [0.6, 0.0]}
    }
    mapping |= {"edges": [], "outputs": {"c": ["pot.A", "pot.M"]}}
    run = lab.run(lab.from_dict(mapping), ts=TIMES, solver=TIGHT)
    assert_analytic(run.outputs["c"][:, 0], np.exp(-0.3 * TIMES))
    np.testing.assert_array_equal(run.outputs["c"][:, 1], 0.5)
    dimer = lab.from_dict(mapping).replace("nodes.pot.k", [0.0, 0.5])
    out = lab.run(dimer, ts=TIMES, solver=TIGHT)
    assert_analytic(out.outputs["c"][:, 0], 1 / (1 + TIMES))
    assert out.diagnostics["min_concentration"] >= -NEGATIVITY_ATOL
    mapping["reactions"] = []
    mapping["nodes"]["pot"]["k"] = []
    assert lab.run(lab.from_dict(mapping), ts=[0.0, 1.0]).status == "ok"


def test_gradient_through_the_translated_network():
    network, params, c0 = to_network(lab.example("reacting_cstr"))
    solver = birn.SolverConfig(method="rk4", rk4_substeps=20)

    def outlet(k):
        edited = params._replace(rate_constants=jnp.reshape(k, (1, 1)))
        return birn.simulate(network, edited, c0, jnp.array([0.0, 3.0]), solver).concentrations[
            -1, 0, 0
        ]

    expected = (outlet(0.3 + FD_STEP) - outlet(0.3 - FD_STEP)) / (2 * FD_STEP)
    np.testing.assert_allclose(
        jax.grad(outlet)(0.3), expected, rtol=GRADIENT_RTOL, atol=GRADIENT_ATOL
    )


def test_a_solver_that_gives_up_is_reported_and_kept(tmp_path):
    solver = birn.SolverConfig(method="tsit5", max_steps=2)
    run = lab.run(lab.example("exchange_pair"), ts=[0.0, 50.0], solver=solver)
    assert run.status == "failed" and "within 2 steps" in run.diagnostics["failure"]
    assert run.diagnostics["min_concentration"] is None
    assert "failure:" in run.summary()
    run.export(tmp_path / "failed")
    assert '"status": "failed"' in (tmp_path / "failed" / "summary.json").read_text()


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({}, "need ts"),
        ({"ts": [0.0]}, "at least two"),
        ({"ts": [0.0, 0.0]}, "strictly increasing"),
        ({"ts": [0.0, np.inf]}, "finite"),
        ({"ts": [0.0, 1.0], "dt": 1.0}, "not inputs or dt"),
        ({"ts": [0.0, 1.0], "inputs": {"u": [1.0]}}, "time-dependent feeds"),
    ],
)
def test_run_arguments_are_checked(arguments, message):
    with pytest.raises(lab.LabError, match=message):
        lab.run(lab.example("exchange_pair"), **arguments)
