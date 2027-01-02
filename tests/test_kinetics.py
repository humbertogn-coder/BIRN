import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import ReactionNetwork, inverse_positive, mass_action_rates, motifs, positive


def test_memory_motif_rates_match_hand_computation():
    net = motifs.memory_motif()
    k = jnp.arange(1.0, 7.0) * 0.5
    a, mf, ms, p = 0.3, 0.2, 0.7, 0.1
    expected = np.array([a, mf, a, ms, a * mf, p]) * np.asarray(k)
    rates = mass_action_rates(jnp.array([a, mf, ms, p]), k, net.reactant_orders)
    np.testing.assert_allclose(rates, expected, rtol=1e-15)


def test_second_order_in_one_species():
    net = ReactionNetwork.from_dicts(["A", "B"], [({"A": 2}, {"B": 1})])
    rates = mass_action_rates(jnp.array([0.4, 0.0]), jnp.array([3.0]), net.reactant_orders)
    np.testing.assert_allclose(rates, [3.0 * 0.4**2], rtol=1e-15)


def test_zero_order_source_has_constant_rate():
    net = ReactionNetwork.from_dicts(["A"], [({}, {"A": 1})])
    rates = mass_action_rates(jnp.array([5.0]), jnp.array([0.25]), net.reactant_orders)
    np.testing.assert_allclose(rates, [0.25])


def test_batched_concentrations_and_per_compartment_constants():
    net = motifs.memory_motif()
    c = jax.random.uniform(jax.random.PRNGKey(0), (5, 4))
    shared = mass_action_rates(c, jnp.ones(6), net.reactant_orders)
    per_compartment = mass_action_rates(c, jnp.ones((5, 6)), net.reactant_orders)
    assert shared.shape == per_compartment.shape == (5, 6)
    np.testing.assert_allclose(shared, per_compartment)


def test_jacobian_is_finite_at_zero_concentration():
    net = ReactionNetwork.from_dicts(
        ["A", "B", "P"], [({"A": 2}, {"P": 1}), ({"A": 1, "B": 1}, {"P": 1}), ({"P": 1}, {"A": 1})]
    )
    k = jnp.array([1.0, 2.0, 3.0])
    jac = jax.jacrev(lambda c: mass_action_rates(c, k, net.reactant_orders))(jnp.zeros(3))
    assert np.all(np.isfinite(jac))
    # d(k1 A^2)/dA = 0 and d(k2 A B)/dA = 0 at the origin; d(k3 P)/dP = k3.
    np.testing.assert_allclose(jac, [[0, 0, 0], [0, 0, 0], [0, 0, 3.0]])


def test_slightly_negative_states_give_finite_rates():
    net = motifs.memory_motif()
    rates = mass_action_rates(
        jnp.array([-1e-12, 0.5, 0.0, -1e-15]), jnp.ones(6), net.reactant_orders
    )
    assert np.all(np.isfinite(rates))


def test_rate_constant_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        mass_action_rates(jnp.ones(4), jnp.ones(5), motifs.memory_motif().reactant_orders)


@pytest.mark.parametrize("floor", [0.0, 1e-3])
def test_positive_parameterization_round_trip(floor):
    values = jnp.array([1e-6, 0.1, 1.0, 10.0, 50.0]) + floor
    np.testing.assert_allclose(positive(inverse_positive(values, floor), floor), values, rtol=1e-10)
    raw = jnp.array([-50.0, -5.0, 0.0, 5.0, 50.0])
    # >= floor: floor + softplus(-50) rounds to floor in float64 (see docstring).
    assert np.all(np.asarray(positive(raw, floor)) >= floor)
    assert np.all(np.asarray(positive(raw)) > 0.0)
