"""BIRN-Plant causality: no feature may depend on inputs that arrive after it.

Zero tolerance: outputs up to index ``t0`` must be bitwise identical when later inputs
change (specification §7.3 and §7.5).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn.plant import cascade_rollout, cstr_bank, delay_line, tanks_in_series_rates

RATES = jnp.array([0.1, 0.7, 2.0])
DELAYS = jnp.array([0.0, 1.5, 4.0, 6.25])

OPERATORS = {
    "cstr_bank": lambda u: cstr_bank(u, RATES),
    "cascade": lambda u: cascade_rollout(u, tanks_in_series_rates(6, 4.0)),
    "delay_taps": lambda u: delay_line(u, DELAYS, max_delay=7)[0],
    "delay_valid": lambda u: delay_line(u, DELAYS, max_delay=7)[1],
}


@pytest.mark.parametrize("name", sorted(OPERATORS))
@pytest.mark.parametrize("t0", [0, 7, 28])
def test_future_inputs_do_not_change_past_features(name, t0):
    rng = np.random.default_rng(5)
    u = rng.uniform(0.0, 1.0, 30)
    perturbed = u.copy()
    perturbed[t0 + 1 :] = rng.uniform(5.0, 9.0, 30 - t0 - 1)
    operator = jax.jit(OPERATORS[name])
    base, changed = np.asarray(operator(u)), np.asarray(operator(perturbed))
    np.testing.assert_array_equal(base[: t0 + 1], changed[: t0 + 1])
    if t0 < 29 and name != "delay_valid":
        assert not np.array_equal(base[t0 + 1 :], changed[t0 + 1 :])  # the test has power


@pytest.mark.parametrize("name", ["cstr_bank", "cascade", "delay_taps"])
def test_jacobian_wrt_inputs_is_lower_triangular(name):
    u = jnp.linspace(0.1, 0.9, 12)
    jacobian = np.asarray(jax.jacfwd(lambda x: OPERATORS[name](x)[:, -1])(u))
    assert np.all(np.triu(jacobian, k=1) == 0.0)
    assert np.any(jacobian != 0.0)
