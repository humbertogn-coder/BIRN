"""BIRN-Plant causal delay: integer and interpolated taps on a fixed-size history buffer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from birn.plant import delay_buffer_init, delay_buffer_push, delay_buffer_read, delay_line


def reference_taps(u, delays, fill=0.0):
    """Direct NumPy evaluation of z[j] = (1 - a) u[j - d] + a u[j - d - 1]."""
    padded = lambda i: u[i] if i >= 0 else fill  # noqa: E731
    out = np.zeros((len(u), len(delays)))
    for k, tau in enumerate(delays):
        d = int(np.floor(tau))
        a = tau - d
        for j in range(len(u)):
            out[j, k] = (1.0 - a) * padded(j - d) + (a * padded(j - d - 1) if a > 0 else 0.0)
    return out


def test_integer_delays_are_exact_shifts():
    rng = np.random.default_rng(0)
    u = rng.uniform(0.0, 1.0, 40)
    taps, valid = delay_line(u, np.array([0.0, 1.0, 3.0, 10.0]), max_delay=10)
    np.testing.assert_array_equal(taps[:, 0], u)
    for column, d in ((1, 1), (2, 3), (3, 10)):
        np.testing.assert_array_equal(taps[d:, column], u[:-d])
        np.testing.assert_array_equal(taps[:d, column], np.zeros(d))
        np.testing.assert_array_equal(valid[:, column], np.arange(40) >= d)


def test_fractional_delays_match_reference_interpolation():
    rng = np.random.default_rng(1)
    u = rng.normal(size=30)
    delays = np.array([0.25, 1.5, 2.999, 7.0, 7.4])
    taps, valid = delay_line(u, delays, max_delay=8)
    np.testing.assert_allclose(taps, reference_taps(u, delays), rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(valid, np.arange(30)[:, None] >= np.ceil(delays)[None, :])


def test_fill_value_before_the_first_sample():
    taps, valid = delay_line(np.ones(4), np.array([2.0, 2.5]), max_delay=3, fill=-1.0)
    np.testing.assert_allclose(taps[:, 0], [-1.0, -1.0, 1.0, 1.0])
    np.testing.assert_allclose(taps[:, 1], [-1.0, -1.0, 0.0, 1.0])
    np.testing.assert_array_equal(valid[:, 1], [False, False, False, True])


def test_multichannel_inputs_and_streaming_buffer():
    rng = np.random.default_rng(2)
    u = rng.normal(size=(12, 3))
    delays = np.array([0.0, 1.3, 4.0])
    taps, _ = delay_line(u, delays, max_delay=4)
    assert taps.shape == (12, 3, 3)
    for c in range(3):
        np.testing.assert_allclose(taps[:, :, c], reference_taps(u[:, c], delays), atol=1e-14)
    # Streaming use of the buffer gives the same taps as the sequence function. Eager and
    # compiled evaluation of the interpolation differ in the last bit (2.2e-16 measured).
    buffer = delay_buffer_init(4, (3,), dtype=u.dtype)
    assert buffer.shape == (6, 3)  # storage cost: max_delay + 2 samples per channel
    for j in range(12):
        buffer = delay_buffer_push(buffer, u[j])
        np.testing.assert_allclose(delay_buffer_read(buffer, delays), taps[j], rtol=0, atol=1e-14)


def test_delay_line_under_jit():
    u, delays = jnp.linspace(0.0, 1.0, 9), jnp.array([0.5, 2.0])
    jitted = jax.jit(lambda x, d: delay_line(x, d, 3))
    for a, b in zip(jitted(u, delays), delay_line(u, delays, 3), strict=True):
        np.testing.assert_array_equal(a, b)


def test_invalid_arguments():
    u = np.ones(5)
    for bad in (np.array([-0.1]), np.array([3.5]), np.array([np.nan])):
        with pytest.raises(ValueError):
            delay_line(u, bad, max_delay=3)
    for bad in (-1, 2.0, True):
        with pytest.raises(ValueError):
            delay_line(u, np.array([0.0]), max_delay=bad)
    with pytest.raises(ValueError):
        delay_line(np.ones((2, 2, 2)), np.array([0.0]), max_delay=1)
    with pytest.raises(ValueError):
        delay_buffer_push(delay_buffer_init(2, (3,)), np.ones(2))
