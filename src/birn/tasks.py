"""Synthetic benchmark generators (NumPy, independent of the BIRN model code).

Static tasks return ``(X, y)`` with ``X >= 0``. Sequence tasks return ``(u, y)`` of shape
``(T, 1)`` where ``y[n]`` depends only on ``u[0..n]`` (causal targets). The first
``warmup`` entries of a sequence have no valid target and must be excluded from losses.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "delay_task",
    "delayed_product",
    "friedman1",
    "multi_delay_task",
    "narma10",
    "xor_checkerboard",
]


def xor_checkerboard(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``x ~ U[0,1]^2``; ``y = 1`` iff exactly one coordinate exceeds 0.5 (2x2 XOR)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n, 2))
    y = ((x[:, 0] > 0.5) != (x[:, 1] > 0.5)).astype(float)
    return x, y[:, None]


def friedman1(n: int, seed: int, noise: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Friedman #1 regression via scikit-learn: 10 inputs in [0,1], 5 informative.

    ``y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + noise * N(0, 1)``.
    """
    from sklearn.datasets import make_friedman1  # dev/benchmark dependency

    x, y = make_friedman1(n_samples=n, n_features=10, noise=noise, random_state=seed)
    return x, y[:, None]


def delay_task(length: int, delay: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """``u ~ U[0,1]`` i.i.d.; ``y[n] = u[n - delay]``. Returns ``(u, y, warmup=delay)``."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=length)
    y = np.zeros(length)
    y[delay:] = u[: length - delay]
    return u[:, None], y[:, None], delay


def multi_delay_task(
    length: int, delays: tuple[int, ...], seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """``u ~ U[0,1]`` i.i.d.; ``y[n, m] = u[n - delays[m]]`` (recall at several lags at once).

    Same input sequence as ``delay_task`` for the same seed. Returns
    ``(u, y, warmup=max(delays))`` with ``y`` of shape ``(length, len(delays))``.
    """
    if len(delays) == 0 or any(int(d) != d or d < 0 for d in delays):
        raise ValueError("delays must be nonnegative integers")
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=length)
    y = np.zeros((length, len(delays)))
    for column, delay in enumerate(delays):
        y[delay:, column] = u[: length - delay]
    return u[:, None], y, int(max(delays))


def delayed_product(length: int, delay: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """``u ~ U[0,1]`` i.i.d.; ``y[n] = u[n] * u[n - delay]``. Returns ``(u, y, warmup=delay)``."""
    if int(delay) != delay or delay < 1:
        raise ValueError("delay must be a positive integer")
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=length)
    y = np.zeros(length)
    y[delay:] = u[delay:] * u[: length - delay]
    return u[:, None], y[:, None], int(delay)


def narma10(length: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """NARMA-10 with ``u ~ U[0, 0.5]``.

    ``s[t+1] = 0.3 s[t] + 0.05 s[t] sum_{i=0}^{9} s[t-i] + 1.5 u[t-9] u[t] + 0.1``, and the
    causal target is ``y[t] = s[t+1]`` (computable from ``u[0..t]``). Returns
    ``(u, y, warmup=10)``. Raises if the recursion diverges.
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.5, size=length)
    s = np.zeros(length + 1)
    for t in range(length):
        history = s[max(0, t - 9) : t + 1].sum()
        lagged = u[t - 9] if t >= 9 else 0.0
        s[t + 1] = 0.3 * s[t] + 0.05 * s[t] * history + 1.5 * lagged * u[t] + 0.1
    if not np.all(np.isfinite(s)) or np.max(np.abs(s)) > 10:
        raise RuntimeError("NARMA-10 recursion diverged; use another seed.")
    return u[:, None], s[1:, None], 10
