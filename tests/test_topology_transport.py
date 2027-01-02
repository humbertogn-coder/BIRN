import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn import topology
from birn.transport import directed_transport, passive_exchange


@pytest.mark.parametrize(
    ("edges", "expected_count"),
    [
        (topology.no_edges(3), 0),
        (topology.chain(1), 0),
        (topology.chain(4), 3),
        (topology.chain(4, directed=True), 3),
        (topology.ring(1), 0),
        (topology.ring(2), 1),
        (topology.ring(2, directed=True), 2),
        (topology.ring(4), 4),
        (topology.star(5), 4),
        (topology.complete(4), 6),
        (topology.complete(4, directed=True), 12),
        (topology.bidirectional(topology.chain(3, directed=True), 3), 4),
    ],
)
def test_edge_counts(edges, expected_count):
    assert edges.shape == (expected_count, 2)


def test_undirected_edges_are_canonical():
    edges = topology.validate_edges([[2, 0], [1, 2]], 3, directed=False)
    np.testing.assert_array_equal(edges, [[0, 2], [1, 2]])


@pytest.mark.parametrize(
    ("edges", "directed"),
    [
        ([[0, 0]], False),  # self-loop
        ([[0, 3]], False),  # out of range
        ([[0, 1], [1, 0]], False),  # same membrane twice
        ([[0, 1], [0, 1]], True),  # duplicate directed edge
        ([[0, 1, 2]], True),  # wrong shape
    ],
)
def test_invalid_edges_are_rejected(edges, directed):
    with pytest.raises(ValueError):
        topology.validate_edges(edges, 3, directed=directed)


def test_opposite_directed_edges_are_distinct():
    edges = topology.validate_edges([[0, 1], [1, 0]], 2, directed=True)
    assert edges.shape == (2, 2)


def test_passive_exchange_conserves_and_flows_down_the_gradient():
    key_c, key_g = jax.random.split(jax.random.PRNGKey(1))
    c = jax.random.uniform(key_c, (4, 3), minval=0.1, maxval=2.0)
    g = jax.random.uniform(key_g, (4, 3), minval=0.1, maxval=1.0)
    dn = passive_exchange(c, topology.ring(4), g)
    np.testing.assert_allclose(jnp.sum(dn, axis=0), 0.0, atol=1e-15)

    two = jnp.array([[1.0], [0.25]])
    dn_two = passive_exchange(two, topology.chain(2), jnp.array([[0.5]]))
    np.testing.assert_allclose(dn_two, [[-0.375], [0.375]], rtol=1e-15)


def test_passive_exchange_vanishes_for_uniform_concentrations():
    c = jnp.tile(jnp.array([[0.3, 1.2]]), (5, 1))
    dn = passive_exchange(c, topology.complete(5), 0.7)
    np.testing.assert_allclose(dn, 0.0, atol=1e-16)


def test_directed_transport_conserves_and_depends_only_on_source():
    c = jnp.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
    edges = topology.validate_edges([[0, 1], [1, 2]], 3, directed=True)
    g = jnp.array([[0.5, 0.5], [0.1, 0.2]])
    dn = directed_transport(c, edges, g)
    np.testing.assert_allclose(jnp.sum(dn, axis=0), 0.0, atol=1e-15)
    expected = np.array([[-1.0, 0.0], [1.0, -0.6], [0.0, 0.6]])
    np.testing.assert_allclose(dn, expected, rtol=1e-15)


def test_conductance_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        passive_exchange(jnp.ones((3, 2)), topology.chain(3), jnp.ones((3, 2)))
