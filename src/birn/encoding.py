"""Mapping data to nonnegative chemical inputs.

Reactor inputs (initial or feed concentrations) must be nonnegative. Features that are
already nonnegative can be used directly after train-only scaling. Signed features are
split into positive and negative channels so that the sign is not discarded:

    x  ->  [relu(x), relu(-x)]

Note that this split is itself piecewise linear with a kink at zero; a model that is
linear in the channels is therefore not linear in ``x``. Benchmarks that test whether the
*reactor* supplies nonlinearity should use nonnegative inputs (see BENCHMARK_PROTOCOL.md).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["MinMaxScaling", "fit_min_max", "split_signed"]


def split_signed(x: jax.Array) -> jax.Array:
    """Concatenate positive and negative parts along the last axis (doubles its size)."""
    x = jnp.asarray(x)
    return jnp.concatenate([jax.nn.relu(x), jax.nn.relu(-x)], axis=-1)


class MinMaxScaling(NamedTuple):
    """Affine map to ``[0, 1]`` fitted on training data only."""

    minimum: np.ndarray
    scale: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply the training-set map. Out-of-range values are *not* clipped."""
        return (np.asarray(x) - self.minimum) / self.scale


def fit_min_max(x_train: np.ndarray) -> MinMaxScaling:
    x_train = np.asarray(x_train, dtype=float)
    minimum = x_train.min(axis=0)
    scale = x_train.max(axis=0) - minimum
    scale = np.where(scale > 0, scale, 1.0)
    return MinMaxScaling(minimum, scale)
