"""Generic gradient-based training loop with validation-based model selection."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

__all__ = ["FitResult", "TrainingConfig", "fit"]


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization budget and settings, identical across models in a comparison.

    ``clip_norm`` applies global-norm gradient clipping as a documented optimization
    safeguard (master spec §4.5); ``None`` disables it.
    """

    steps: int = 2000
    learning_rate: float = 1e-2
    weight_decay: float = 0.0
    batch_size: int | None = 64
    clip_norm: float | None = 1.0
    eval_every: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        if self.steps < 1 or self.eval_every < 1:
            raise ValueError("steps and eval_every must be >= 1.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")


class FitResult(NamedTuple):
    params: Any  # parameters with the best validation loss
    best_step: int
    best_validation: float
    history: dict[str, list[float]]
    failed: bool  # a non-finite training loss stopped the run
    wall_time_s: float
    compile_time_s: float


def _optimizer(config: TrainingConfig) -> optax.GradientTransformation:
    adam = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    if config.clip_norm is None:
        return adam
    return optax.chain(optax.clip_by_global_norm(config.clip_norm), adam)


def fit(
    loss_fn: Callable[[Any, Any], jax.Array],
    params: Any,
    train_data: Any,
    config: TrainingConfig,
    validation_fn: Callable[[Any], jax.Array] | None = None,
) -> FitResult:
    """Minimize ``loss_fn(params, batch)`` with AdamW on minibatches of ``train_data``.

    ``train_data`` is a pytree of arrays sharing a leading sample axis. ``validation_fn``
    returns a scalar evaluated every ``eval_every`` steps; the parameters with the lowest
    validation value are returned (the training loss is used if no function is given).
    Test data must never be passed here.
    """
    optimizer = _optimizer(config)
    opt_state = optimizer.init(params)
    leaves = jax.tree_util.tree_leaves(train_data)
    n_samples = leaves[0].shape[0]
    batch_size = n_samples if config.batch_size is None else min(config.batch_size, n_samples)
    rng = np.random.default_rng(config.seed)

    @jax.jit
    def step(params, opt_state, batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    evaluate = jax.jit(validation_fn) if validation_fn is not None else None
    history: dict[str, list[float]] = {"step": [], "train_loss": [], "validation": []}
    best = (np.inf, params, 0)
    failed = False
    start = time.perf_counter()
    compile_time = 0.0
    for i in range(config.steps):
        index = rng.choice(n_samples, size=batch_size, replace=False)
        batch = jax.tree_util.tree_map(lambda a, index=index: a[index], train_data)
        t0 = time.perf_counter()
        params, opt_state, loss = step(params, opt_state, batch)
        loss = float(loss)
        if i == 0:
            compile_time = time.perf_counter() - t0
        if not np.isfinite(loss):
            failed = True
            break
        if i % config.eval_every == 0 or i == config.steps - 1:
            value = float(evaluate(params)) if evaluate is not None else loss
            history["step"].append(i)
            history["train_loss"].append(loss)
            history["validation"].append(value)
            if np.isfinite(value) and value < best[0]:
                best = (value, jax.tree_util.tree_map(jnp.array, params), i)
    return FitResult(
        params=best[1],
        best_step=int(best[2]),
        best_validation=float(best[0]),
        history=history,
        failed=failed,
        wall_time_s=time.perf_counter() - start,
        compile_time_s=compile_time,
    )
