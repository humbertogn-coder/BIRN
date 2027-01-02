"""Causal signal-mode delay with linear interpolation (PFR-inspired pure delay).

For a delay ``tau`` measured in sampling intervals of a regular grid, write
``tau = d + alpha`` with ``d = floor(tau)`` and ``0 <= alpha < 1``; the tap is

    z[j] = (1 - alpha) * u[j - d] + alpha * u[j - d - 1].

The map is piecewise linear in ``tau``: its derivative is ``u[j - d - 1] - u[j - d]`` inside
every interval ``(d, d + 1)`` and jumps at integer ``tau`` (knots). At a knot automatic
differentiation returns the right-hand derivative. This is an interpolated tap on a stored
history, not a differentiable integer index and not a model of variable-velocity plug flow.

Storage: the history buffer holds ``max_delay + 2`` samples per channel. That number, not
the number of taps, is the memory cost to report when comparing models.

Signal mode only: no material inventory is tracked. Irregular grids are not supported here.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["delay_buffer_init", "delay_buffer_push", "delay_buffer_read", "delay_line"]


def _check_max_delay(max_delay: int) -> int:
    if isinstance(max_delay, bool) or not isinstance(max_delay, (int, np.integer)) or max_delay < 0:
        raise ValueError("max_delay must be a nonnegative integer")
    return int(max_delay)


def delay_buffer_init(
    max_delay: int, sample_shape: tuple[int, ...] = (), fill: float = 0.0, dtype=None
) -> jax.Array:
    """History buffer of shape ``(max_delay + 2, *sample_shape)`` filled with ``fill``.

    ``fill`` is the documented value of the signal before the first sample.
    """
    max_delay = _check_max_delay(max_delay)
    return jnp.full((max_delay + 2, *sample_shape), fill, dtype=dtype)


def delay_buffer_push(buffer: jax.Array, sample: jax.Array) -> jax.Array:
    """Insert the newest sample at index 0 and drop the oldest one."""
    sample = jnp.asarray(sample, dtype=buffer.dtype)
    if sample.shape != buffer.shape[1:]:
        raise ValueError("sample shape does not match the buffer")
    return jnp.concatenate([sample[None], buffer[:-1]], axis=0)


def delay_buffer_read(buffer: jax.Array, delays: jax.Array) -> jax.Array:
    """Interpolated taps at ``delays`` (in sampling intervals); shape ``(K, *sample_shape)``.

    After pushing ``u[j]``, ``buffer[i] = u[j - i]``. Concrete delays outside
    ``[0, max_delay]`` raise; traced delays are clamped to that range, so trainable delays
    must use a bounded parameterisation.
    """
    delays = jnp.asarray(delays)
    if delays.ndim != 1:
        raise ValueError("delays must have shape (K,)")
    max_delay = buffer.shape[0] - 2
    if not isinstance(delays, jax.core.Tracer):
        concrete = np.asarray(delays)
        if (
            not np.all(np.isfinite(concrete))
            or np.any(concrete < 0.0)
            or np.any(concrete > max_delay)
        ):
            raise ValueError(f"delays must lie in [0, {max_delay}]")
    delays = jnp.clip(delays, 0.0, float(max_delay))
    whole = jax.lax.stop_gradient(jnp.floor(delays))
    index = whole.astype(jnp.int32)
    alpha = (delays - whole).reshape((-1,) + (1,) * (buffer.ndim - 1))
    return (1.0 - alpha) * buffer[index] + alpha * buffer[index + 1]


def delay_line(
    inputs: jax.Array, delays: jax.Array, max_delay: int, fill: float = 0.0
) -> tuple[jax.Array, jax.Array]:
    """Delayed copies of a sequence: returns ``(taps, valid)``.

    ``inputs`` has shape ``(T,)`` or ``(T, C)``; ``taps`` has shape ``(T, K)`` or
    ``(T, K, C)`` with ``taps[j, k]`` the input delayed by ``delays[k]`` intervals, read
    after ``inputs[j]`` has been observed. ``valid[j, k]`` is ``True`` when the tap uses
    observed samples only (``j >= ceil(delays[k])``); otherwise part of it is ``fill``.
    Row ``j`` never depends on ``inputs[j + 1:]``.
    """
    inputs = jnp.asarray(inputs)
    delays = jnp.asarray(delays)
    if inputs.ndim not in (1, 2):
        raise ValueError("inputs must have shape (T,) or (T, C)")
    buffer = delay_buffer_init(max_delay, inputs.shape[1:], fill, inputs.dtype)
    delay_buffer_read(buffer, delays)  # validates concrete delays before tracing the scan

    def body(buf, sample):
        buf = delay_buffer_push(buf, sample)
        return buf, delay_buffer_read(buf, delays)

    _, taps = jax.lax.scan(body, buffer, inputs)
    steps = jnp.arange(inputs.shape[0])[:, None]
    valid = steps >= jnp.ceil(jnp.clip(delays, 0.0, float(max_delay)))[None, :]
    return taps, valid
