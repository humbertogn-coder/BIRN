"""Reference models for comparisons (master spec §7.2).

Linear models use scikit-learn; neural baselines use Equinox modules split into a
trainable-array pytree and a static part so that they share :func:`birn.training.fit`
with the reactor models.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "GRURegressor",
    "lagged_inputs",
    "make_gru",
    "make_mlp",
    "split_module",
]


def split_module(module: eqx.Module) -> tuple[object, Callable]:
    """Return ``(params, apply)`` with ``apply(params, *args) == module(*args)``."""
    params, static = eqx.partition(module, eqx.is_inexact_array)

    def apply(params, *args):
        return eqx.combine(params, static)(*args)

    return params, apply


def make_mlp(key: jax.Array, n_inputs: int, n_outputs: int, width: int = 16, depth: int = 1):
    """Tanh MLP; ``apply(params, x)`` maps one sample ``(n_inputs,) -> (n_outputs,)``."""
    module = eqx.nn.MLP(n_inputs, n_outputs, width, depth, activation=jnp.tanh, key=key)
    return split_module(module)


class GRURegressor(eqx.Module):
    """GRU cell scanned over a sequence with a linear readout of the hidden state."""

    cell: eqx.nn.GRUCell
    readout: eqx.nn.Linear

    def __init__(self, n_inputs: int, n_outputs: int, hidden: int, *, key: jax.Array):
        k_cell, k_out = jax.random.split(key)
        self.cell = eqx.nn.GRUCell(n_inputs, hidden, key=k_cell)
        self.readout = eqx.nn.Linear(hidden, n_outputs, key=k_out)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        def body(h, u):
            h = self.cell(u, h)
            return h, self.readout(h)

        h0 = jnp.zeros(self.cell.hidden_size, dtype=inputs.dtype)
        _, outputs = jax.lax.scan(body, h0, inputs)
        return outputs


def make_gru(key: jax.Array, n_inputs: int, n_outputs: int, hidden: int):
    """``apply(params, inputs)`` maps ``(T, n_inputs) -> (T, n_outputs)``."""
    return split_module(GRURegressor(n_inputs, n_outputs, hidden, key=key))


def lagged_inputs(u: np.ndarray, lags: int) -> np.ndarray:
    """Features ``[u[n], u[n-1], ..., u[n-lags+1]]`` (zeros before the sequence start)."""
    u = np.asarray(u, dtype=float)
    length, width = u.shape
    out = np.zeros((length, width * lags))
    for k in range(lags):
        out[k:, k * width : (k + 1) * width] = u[: length - k]
    return out
