"""Linear readout shared by all reactor models (kept deliberately weak, master spec §4.4)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["init_linear_readout", "linear_readout"]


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
