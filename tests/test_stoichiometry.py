import numpy as np
import pytest

from birn import ReactionNetwork, conservation_laws, is_conserved, motifs


def _in_row_space(vector, basis):
    vector = np.asarray(vector, dtype=float)
    projection = basis.T @ (basis @ vector)
    return np.allclose(projection, vector, atol=1e-12)


def test_catalyst_has_kinetic_order_but_zero_net_stoichiometry():
    net = motifs.memory_motif()
    a, m_fast, p = (net.species_index(s) for s in ("A", "M_fast", "P"))
    catalytic = 4
    assert net.reactant_orders[m_fast, catalytic] == 1
    assert net.product_coefficients[m_fast, catalytic] == 1
    assert net.stoichiometric_matrix[m_fast, catalytic] == 0
    assert net.stoichiometric_matrix[a, catalytic] == -1
    assert net.stoichiometric_matrix[p, catalytic] == 1


def test_memory_motif_and_linear_ablation_conserve_total_amount():
    for net in (motifs.memory_motif(), motifs.memory_motif_linear()):
        assert net.n_species == 4 and net.n_reactions == 6
        assert is_conserved(net.stoichiometric_matrix, np.ones(4))
        laws = conservation_laws(net.stoichiometric_matrix)
        assert laws.shape == (1, 4)
        assert _in_row_space(np.ones(4), laws)


def test_linear_ablation_has_only_first_order_reactions():
    orders = motifs.memory_motif_linear().reactant_orders
    assert np.all(orders.sum(axis=0) == 1)
    assert motifs.memory_motif().reactant_orders.sum(axis=0).max() == 2


def test_bimolecular_conserved_moieties():
    s = motifs.bimolecular().stoichiometric_matrix
    laws = conservation_laws(s)
    assert laws.shape == (2, 3)
    assert _in_row_space([1, 0, 1], laws)  # A + P
    assert _in_row_space([0, 1, 1], laws)  # B + P
    assert not is_conserved(s, [1, 1, 1])  # A + B + P is not conserved


def test_equations_are_human_readable():
    assert motifs.bimolecular().equations() == ("A + B -> P",)
    assert motifs.first_order_decay().reaction_names == ("A -> B",)


def test_inert_network_conserves_every_species():
    net = ReactionNetwork.inert(["X", "Y"])
    assert net.n_reactions == 0
    np.testing.assert_array_equal(conservation_laws(net.stoichiometric_matrix), np.eye(2))


def test_arrays_are_read_only():
    net = motifs.first_order_decay()
    with pytest.raises(ValueError):
        net.reactant_orders[0, 0] = 3


@pytest.mark.parametrize(
    ("species", "reactants", "products"),
    [
        (["A", "B"], [[-1], [0]], [[0], [1]]),  # negative order
        (["A", "B"], [[0.5], [0]], [[0], [1]]),  # non-integer order
        (["A", "B"], [[1], [0]], [[0], [1], [0]]),  # shape mismatch
        (["A", "A"], [[1], [0]], [[0], [1]]),  # duplicate species
        (["A", "B"], [[1, 1], [0, 0]], [[0, 1], [1, 0]]),  # second reaction has no net effect
        (["A"], [[1], [0]], [[0], [1]]),  # rows do not match species
    ],
)
def test_invalid_networks_are_rejected(species, reactants, products):
    with pytest.raises(ValueError):
        ReactionNetwork(tuple(species), np.array(reactants), np.array(products))


def test_unknown_species_in_dict_is_rejected():
    with pytest.raises(ValueError, match="Unknown species"):
        ReactionNetwork.from_dicts(["A"], [({"A": 1}, {"B": 1})])
