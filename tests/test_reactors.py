"""Reactor balances against analytic solutions, invariants and failure behaviour."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import (
    CompartmentNetwork,
    NetworkParameters,
    ReactionNetwork,
    SolverConfig,
    batch_reactor,
    conservation_residual,
    cstr,
    moiety_totals,
    motifs,
    simulate,
    species_balance_residual,
    topology,
)
from tolerances import (
    ANALYTIC_ATOL,
    ANALYTIC_RTOL,
    CONSERVATION_ATOL,
    NEGATIVITY_ATOL,
    ROUNDOFF_INVARIANT_ATOL,
    TIGHT,
)

ACCURATE_SOLVERS = [
    TIGHT,
    SolverConfig(method="dopri5", rtol=1e-10, atol=1e-12),
    SolverConfig(method="kvaerno5", rtol=1e-10, atol=1e-12),
    SolverConfig(method="rk4", rk4_substeps=200),
]


def assert_analytic(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=ANALYTIC_RTOL, atol=ANALYTIC_ATOL)


# ---------------------------------------------------------------------- batch kinetics
@pytest.mark.parametrize("solver", ACCURATE_SOLVERS, ids=lambda s: s.method)
def test_first_order_decay_matches_analytic(solver):
    k, ts = 1.3, jnp.linspace(0.0, 4.0, 41)
    traj = simulate(
        batch_reactor(motifs.first_order_decay()),
        NetworkParameters(rate_constants=jnp.array([k])),
        jnp.array([1.0, 0.0]),
        ts,
        solver,
    )
    exact_a = np.exp(-k * np.asarray(ts))
    assert bool(traj.success)
    assert_analytic(traj.concentrations[:, 0, 0], exact_a)
    assert_analytic(traj.concentrations[:, 0, 1], 1.0 - exact_a)


def test_rk4_observed_order_of_accuracy_is_four():
    k, ts = 1.5, jnp.array([0.0, 2.0])
    network = batch_reactor(motifs.first_order_decay())
    params = NetworkParameters(rate_constants=jnp.array([k]))
    errors = []
    # 16-64 substeps (h k <= 0.19) is the asymptotic regime; at 8 substeps (h k = 0.375)
    # the observed order was 4.23 (pre-asymptotic), see docs/STATUS.md.
    for substeps in (16, 32, 64):
        traj = simulate(network, params, [1.0, 0.0], ts, SolverConfig("rk4", rk4_substeps=substeps))
        errors.append(abs(float(traj.concentrations[-1, 0, 0]) - np.exp(-k * 2.0)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all((orders > 3.8) & (orders < 4.2)), orders


@pytest.mark.parametrize(("a0", "b0"), [(1.0, 0.6), (0.8, 0.8)])
def test_bimolecular_matches_analytic(a0, b0):
    k, ts = 2.0, jnp.linspace(0.0, 5.0, 51)
    t = np.asarray(ts)
    if a0 == b0:
        exact_a = a0 / (1.0 + k * a0 * t)
    else:
        d = b0 - a0
        exact_a = d * a0 / (b0 * np.exp(k * d * t) - a0)
    traj = simulate(
        batch_reactor(motifs.bimolecular()),
        NetworkParameters(rate_constants=jnp.array([k])),
        jnp.array([a0, b0, 0.0]),
        ts,
        TIGHT,
    )
    c = traj.concentrations[:, 0, :]
    assert_analytic(c[:, 0], exact_a)
    assert_analytic(c[:, 1], exact_a + (b0 - a0))
    assert_analytic(c[:, 2], a0 - exact_a)
    moieties = jnp.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])  # A + P, B + P
    assert float(conservation_residual(traj, moieties)) <= CONSERVATION_ATOL


# ---------------------------------------------------------------------- CSTR
def test_cstr_first_order_transient_and_steady_state():
    volume, flow, k = 2.0, 0.5, 0.8
    dilution = flow / volume
    feed = jnp.array([1.5, 0.0])
    c0 = np.array([0.2, 0.3])
    # B relaxes with rate F/V = 0.25 (A with F/V + k), so steady state needs t >> 1/0.25.
    ts = jnp.linspace(0.0, 150.0, 151)
    t = np.asarray(ts)
    traj = simulate(
        cstr(motifs.first_order_decay(), volume=volume),
        NetworkParameters(
            rate_constants=jnp.array([k]), flow_rate=jnp.array([flow]), feed_concentration=feed
        ),
        c0,
        ts,
        TIGHT,
    )
    a_ss = dilution * 1.5 / (dilution + k)
    exact_a = a_ss + (c0[0] - a_ss) * np.exp(-(dilution + k) * t)
    exact_total = 1.5 + (c0.sum() - 1.5) * np.exp(-dilution * t)
    c = traj.concentrations[:, 0, :]
    assert_analytic(c[:, 0], exact_a)
    assert_analytic(c[:, 1], exact_total - exact_a)
    assert_analytic(c[-1], [a_ss, k * a_ss / dilution])


# ---------------------------------------------------------------------- transport
def test_two_compartment_passive_exchange_with_unequal_volumes():
    v1, v2, g = 1.0, 3.0, 0.7
    network = CompartmentNetwork(
        ReactionNetwork.inert(["X"]), 2, volumes=[v1, v2], passive_edges=topology.chain(2)
    )
    params = NetworkParameters(rate_constants=jnp.zeros(0), passive_conductance=jnp.array([[g]]))
    c0 = jnp.array([[2.0], [0.4]])
    ts = jnp.linspace(0.0, 6.0, 31)
    traj = simulate(network, params, c0, ts, TIGHT)
    c_eq = (v1 * 2.0 + v2 * 0.4) / (v1 + v2)
    delta = 1.6 * np.exp(-g * (1.0 / v1 + 1.0 / v2) * np.asarray(ts))
    assert_analytic(traj.concentrations[:, 0, 0], c_eq + v2 / (v1 + v2) * delta)
    assert_analytic(traj.concentrations[:, 1, 0], c_eq - v1 / (v1 + v2) * delta)
    assert float(conservation_residual(traj, jnp.ones(1))) <= CONSERVATION_ATOL


def test_directed_transport_between_two_compartments():
    v0, g = 0.5, 0.3
    network = CompartmentNetwork(
        ReactionNetwork.inert(["X"]),
        2,
        volumes=[v0, 2.0],
        directed_edges=topology.chain(2, directed=True),
    )
    params = NetworkParameters(rate_constants=jnp.zeros(0), directed_conductance=jnp.array([[g]]))
    ts = jnp.linspace(0.0, 5.0, 26)
    traj = simulate(network, params, jnp.array([[1.0], [0.1]]), ts, TIGHT)
    decay = np.exp(-g * np.asarray(ts) / v0)
    assert_analytic(traj.amounts[:, 0, 0], v0 * 1.0 * decay)
    assert_analytic(traj.amounts[:, 1, 0], 2.0 * 0.1 + v0 * 1.0 * (1.0 - decay))


# ---------------------------------------------------------------------- invariants
def _heterogeneous_ring(seed=0):
    n = 4
    network = CompartmentNetwork(
        motifs.memory_motif(),
        n,
        volumes=[1.0, 2.0, 0.5, 1.5],
        passive_edges=topology.ring(n),
        directed_edges=topology.chain(n, directed=True),
    )
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    params = NetworkParameters(
        rate_constants=10.0 ** jax.random.uniform(keys[0], (n, 6), minval=-1.0, maxval=1.0),
        passive_conductance=jax.random.uniform(keys[1], (n, 4), minval=0.05, maxval=1.0),
        directed_conductance=jax.random.uniform(keys[2], (n - 1, 4), minval=0.05, maxval=0.5),
    )
    c0 = jax.random.uniform(keys[3], (n, 4))
    return network, params, c0


def test_closed_ring_conserves_total_moiety_with_accurate_solver():
    network, params, c0 = _heterogeneous_ring()
    traj = simulate(network, params, c0, jnp.linspace(0.0, 5.0, 21), TIGHT)
    assert float(conservation_residual(traj, jnp.ones(4))) <= CONSERVATION_ATOL
    assert float(jnp.min(traj.concentrations)) >= -NEGATIVITY_ATOL


def test_linear_invariant_is_preserved_at_roundoff_even_with_coarse_rk4():
    network, params, c0 = _heterogeneous_ring()
    coarse = SolverConfig(method="rk4", rk4_substeps=5)
    traj = simulate(network, params, c0, jnp.linspace(0.0, 5.0, 21), coarse)
    assert bool(traj.success)
    assert float(conservation_residual(traj, jnp.ones(4))) <= ROUNDOFF_INVARIANT_ATOL


def test_open_network_species_balance_closes_with_counters():
    network = CompartmentNetwork(
        motifs.memory_motif(),
        2,
        volumes=[1.0, 2.5],
        passive_edges=topology.chain(2),
        throughflow=True,
    )
    params = NetworkParameters(
        rate_constants=jnp.array([2.0, 1.0, 0.2, 0.1, 3.0, 0.5]),
        passive_conductance=0.4,
        flow_rate=jnp.array([0.4, 0.0]),
        feed_concentration=jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
    )
    ts = jnp.linspace(0.0, 10.0, 41)
    traj = simulate(network, params, jnp.zeros((2, 4)), ts, TIGHT, track_exchange=True)
    assert float(species_balance_residual(traj, network)) <= CONSERVATION_ATOL
    # Constant feed: cumulative inflow of A into compartment 0 is exactly F c_in t.
    np.testing.assert_allclose(traj.cumulative_inflow[:, 0, 0], 0.4 * np.asarray(ts), atol=1e-12)
    totals = moiety_totals(traj.amounts, jnp.ones(4))[:, 0]
    exchanged = jnp.sum(traj.cumulative_inflow - traj.cumulative_outflow, axis=(-2, -1))
    np.testing.assert_allclose(totals - totals[0], exchanged, atol=CONSERVATION_ATOL)


def test_accounting_does_not_change_the_state_trajectory():
    network, params, c0 = _heterogeneous_ring()
    solver = SolverConfig(method="rk4", rk4_substeps=20)
    ts = jnp.linspace(0.0, 2.0, 5)
    plain = simulate(network, params, c0, ts, solver)
    counted = simulate(network, params, c0, ts, solver, track_exchange=True)
    np.testing.assert_allclose(plain.amounts, counted.amounts, rtol=0, atol=1e-14)


def test_disconnected_compartments_match_independent_batch_reactors():
    volumes = [1.0, 2.0, 0.5]
    rates = jnp.array([[2.0, 1.0, 0.2, 0.1, 3.0, 0.5], [1.0] * 6, [0.3, 4.0, 1.0, 0.2, 8.0, 0.1]])
    c0 = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.2, 0.3, 0.1, 0.4], [0.0, 0.5, 0.5, 0.0]])
    ts = jnp.linspace(0.0, 3.0, 7)
    solver = SolverConfig(method="rk4", rk4_substeps=50)
    network = CompartmentNetwork(motifs.memory_motif(), 3, volumes=volumes)
    joint = simulate(network, NetworkParameters(rate_constants=rates), c0, ts, solver)
    for i, volume in enumerate(volumes):
        single = simulate(
            batch_reactor(motifs.memory_motif(), volume=volume),
            NetworkParameters(rate_constants=rates[i]),
            c0[i],
            ts,
            solver,
        )
        np.testing.assert_allclose(
            joint.concentrations[:, i], single.concentrations[:, 0], atol=1e-13
        )


# ---------------------------------------------------------------------- JAX transformations
def test_simulate_under_jit_and_vmap():
    network, params, _ = _heterogeneous_ring()
    solver = SolverConfig(method="rk4", rk4_substeps=10)
    ts = jnp.linspace(0.0, 1.0, 3)
    batch = jax.random.uniform(jax.random.PRNGKey(3), (5, 4, 4))

    def final_state(c0):
        return simulate(network, params, c0, ts, solver).concentrations[-1]

    vectorized = jax.jit(jax.vmap(final_state))(batch)
    looped = jnp.stack([final_state(c0) for c0 in batch])
    np.testing.assert_allclose(vectorized, looped, atol=1e-13)


# ---------------------------------------------------------------------- validation and failures
def test_parameter_validation():
    network, params, c0 = _heterogeneous_ring()
    ts = jnp.array([0.0, 1.0])
    bad = [
        params._replace(passive_conductance=None),
        params._replace(rate_constants=jnp.ones(5)),
        params._replace(directed_conductance=jnp.ones((4, 4))),
        params._replace(flow_rate=jnp.ones(4)),
    ]
    for candidate in bad:
        with pytest.raises(ValueError):
            simulate(network, candidate, c0, ts)
    batch = batch_reactor(motifs.first_order_decay())
    with pytest.raises(ValueError, match="no such edges"):
        simulate(batch, NetworkParameters(jnp.ones(1), passive_conductance=1.0), [1.0, 0.0], ts)
    with pytest.raises(ValueError, match="throughflow"):
        simulate(cstr(motifs.first_order_decay()), NetworkParameters(jnp.ones(1)), [1.0, 0.0], ts)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_compartments": 0},
        {"n_compartments": 2, "volumes": [1.0, 0.0]},
        {"n_compartments": 2, "volumes": [1.0, 2.0, 3.0]},
        {"n_compartments": 2, "passive_edges": [[0, 2]]},
    ],
)
def test_structure_validation(kwargs):
    with pytest.raises(ValueError):
        CompartmentNetwork(motifs.first_order_decay(), **kwargs)


def test_solver_and_time_grid_validation():
    with pytest.raises(ValueError):
        SolverConfig(method="euler")
    with pytest.raises(ValueError):
        SolverConfig(rtol=-1.0)
    network = batch_reactor(motifs.first_order_decay())
    params = NetworkParameters(jnp.ones(1))
    for ts in ([0.0], [0.0, 1.0, 1.0], [1.0, 0.0]):
        with pytest.raises(ValueError):
            simulate(network, params, [1.0, 0.0], jnp.asarray(ts))


def test_failed_adaptive_solve_raises_or_is_flagged():
    network = batch_reactor(motifs.first_order_decay())
    params = NetworkParameters(jnp.array([50.0]))
    ts = jnp.array([0.0, 100.0])
    with pytest.raises(Exception, match="max_steps"):
        simulate(network, params, [1.0, 0.0], ts, SolverConfig(max_steps=3, throw=True))
    flagged = simulate(network, params, [1.0, 0.0], ts, SolverConfig(max_steps=3, throw=False))
    assert not bool(flagged.success)
