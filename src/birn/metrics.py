"""Evaluation metrics (pure JAX/NumPy, no learned state)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = [
    "accuracy_from_logits",
    "binary_cross_entropy_with_logits",
    "mse",
    "nrmse",
    "r2_score",
    "rmse",
]


def _same_shape(y_true, y_pred) -> tuple[jax.Array, jax.Array]:
    """Refuse silent broadcasting, e.g. ``(n,)`` predictions against ``(n, 1)`` targets."""
    y_true, y_pred = jnp.asarray(y_true), jnp.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}.")
    return y_true, y_pred


def mse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    y_true, y_pred = _same_shape(y_true, y_pred)
    return jnp.mean((y_pred - y_true) ** 2)


def rmse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    return jnp.sqrt(mse(y_true, y_pred))


def nrmse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """RMSE divided by the standard deviation of ``y_true`` (1.0 = mean predictor)."""
    return rmse(y_true, y_pred) / jnp.std(jnp.asarray(y_true))


def r2_score(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Coefficient of determination ``1 - SS_res / SS_tot`` (0.0 = mean predictor)."""
    y_true, y_pred = _same_shape(y_true, y_pred)
    ss_res = jnp.sum((y_true - y_pred) ** 2)
    ss_tot = jnp.sum((y_true - jnp.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot


def binary_cross_entropy_with_logits(labels: jax.Array, logits: jax.Array) -> jax.Array:
    """Mean binary cross-entropy, numerically stable for large ``|logits|``."""
    labels, logits = _same_shape(labels, logits)
    return jnp.mean(jnp.maximum(logits, 0) - logits * labels + jnp.log1p(jnp.exp(-jnp.abs(logits))))


def accuracy_from_logits(labels: jax.Array, logits: jax.Array) -> jax.Array:
    labels, logits = _same_shape(labels, logits)
    return jnp.mean((logits > 0).astype(float) == labels)
