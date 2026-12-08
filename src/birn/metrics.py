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


def mse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    return jnp.mean((jnp.asarray(y_pred) - jnp.asarray(y_true)) ** 2)


def rmse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    return jnp.sqrt(mse(y_true, y_pred))


def nrmse(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """RMSE divided by the standard deviation of ``y_true`` (1.0 = mean predictor)."""
    return rmse(y_true, y_pred) / jnp.std(jnp.asarray(y_true))


def r2_score(y_true: jax.Array, y_pred: jax.Array) -> jax.Array:
    """Coefficient of determination ``1 - SS_res / SS_tot`` (0.0 = mean predictor)."""
    y_true = jnp.asarray(y_true)
    ss_res = jnp.sum((y_true - jnp.asarray(y_pred)) ** 2)
    ss_tot = jnp.sum((y_true - jnp.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot


def binary_cross_entropy_with_logits(labels: jax.Array, logits: jax.Array) -> jax.Array:
    """Mean binary cross-entropy, numerically stable for large ``|logits|``."""
    labels = jnp.asarray(labels)
    logits = jnp.asarray(logits)
    return jnp.mean(jnp.maximum(logits, 0) - logits * labels + jnp.log1p(jnp.exp(-jnp.abs(logits))))


def accuracy_from_logits(labels: jax.Array, logits: jax.Array) -> jax.Array:
    return jnp.mean((jnp.asarray(logits) > 0).astype(float) == jnp.asarray(labels))
