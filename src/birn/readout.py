"""Linear readout shared by all reactor models (kept deliberately weak, master spec §4.4)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["init_linear_readout", "linear_readout", "ridge_fit", "ridge_predict"]


def init_linear_readout(
    key: jax.Array, n_features: int, n_outputs: int, scale: float = 0.1
) -> dict[str, jax.Array]:
    """Weights ``~ N(0, scale^2)``, zero bias."""
    return {
        "weight": scale * jax.random.normal(key, (n_features, n_outputs)),
        "bias": jnp.zeros(n_outputs),
    }


def linear_readout(params: dict[str, jax.Array], features: jax.Array) -> jax.Array:
    """``features @ W + b`` for features of shape ``(..., n_features)``."""
    return features @ params["weight"] + params["bias"]


def ridge_fit(features: jax.Array, targets: jax.Array, alpha: float) -> dict[str, jax.Array]:
    """Closed-form ridge readout on standardized features (differentiable).

    Minimizes ``||y - y_mean - Z w||^2 + alpha * n * ||w||^2`` with ``Z`` the features
    standardized by their sample mean and ``sqrt(var + 1e-12)`` (finite gradients for
    constant features). Equivalent to scikit-learn ``Ridge(alpha * n)`` on ``Z``. Used for
    variable-projection training: the readout is re-solved exactly at every step and the
    gradient flows only into the parameters that generate the features.
    """
    features = jnp.asarray(features)
    targets = jnp.asarray(targets)
    n, p = features.shape
    mean = jnp.mean(features, axis=0)
    scale = jnp.sqrt(jnp.var(features, axis=0) + 1e-12)
    z = (features - mean) / scale
    y_mean = jnp.mean(targets, axis=0)
    gram = z.T @ z + alpha * n * jnp.eye(p, dtype=z.dtype)
    weight = jnp.linalg.solve(gram, z.T @ (targets - y_mean))
    return {"mean": mean, "scale": scale, "weight": weight, "bias": y_mean}


def ridge_predict(fit: dict[str, jax.Array], features: jax.Array) -> jax.Array:
    return ((features - fit["mean"]) / fit["scale"]) @ fit["weight"] + fit["bias"]
