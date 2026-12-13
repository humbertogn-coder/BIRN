import numpy as np

from birn.interrogation import design as d
from birn.interrogation import generators as g


def test_information_is_psd_and_greedy_is_monotone():
    thetas = d.prior_draws(2, 0)
    seqs = g.all_level_sequences()[::97]
    info = d.cell_information(thetas, seqs)
    assert info.shape == (2, seqs.shape[0], 9, 9)
    np.testing.assert_allclose(info, np.swapaxes(info, -1, -2), atol=1e-8)
    assert np.linalg.eigvalsh(info).min() > -1e-6 * np.abs(info).max()
    for kind in ("d", "ds"):
        chosen, values = d.greedy_design(info, kind, 4)
        assert len(chosen) == 4 and np.all(np.diff(values) >= -1e-9)


def test_constant_matrix_and_random_designs():
    assert len(set(d.CONSTANT_MATRIX)) == 8 and set(d.CONSTANT_MATRIX) <= set(range(9))
    np.testing.assert_array_equal(d.random_design(5, 8), d.random_design(5, 8))
    const = d.constant_sequences()
    assert const.shape == (9, g.SEGMENTS) and np.all(const == const[:, :1])
