"""Transport on an undirected graph with conductances ``g`` (one per edge).

Two formulations that must not be mixed (docs/PHYSARUM_MATHEMATICS.md, section 1):

* hydraulic (quasi-steady): ``L(g) P = s``; ``P`` is a potential, nothing accumulates;
* dynamic: ``dx/dt = u - lam x - L(g) x``; ``x`` is an amount per unit capacity.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "dynamic_step",
    "edge_flux",
    "hydraulic_potential",
    "incidence",
    "laplacian",
    "small_world",
    "sparse_random",
]


def incidence(edges: np.ndarray, n: int) -> np.ndarray:
    """Signed incidence matrix ``B`` (edges x nodes): ``(B x)_e = x_i - x_j``."""
    b = np.zeros((len(edges), n))
    rows = np.arange(len(edges))
    b[rows, edges[:, 0]] = 1.0
    b[rows, edges[:, 1]] = -1.0
    return b


def laplacian(b: jax.Array, g: jax.Array) -> jax.Array:
    """Weighted Laplacian ``B^T diag(g) B`` (symmetric, zero row sums, PSD for g >= 0)."""
    return b.T @ (g[:, None] * b)


def edge_flux(b: jax.Array, g: jax.Array, x: jax.Array) -> jax.Array:
    """Signed flux ``J_ij = g_ij (x_i - x_j)``."""
    return g * (b @ x)


def hydraulic_potential(b: jax.Array, g: jax.Array, s: jax.Array) -> jax.Array:
    """Zero-mean solution of ``L(g) P = s``.

    The Laplacian of a connected graph has the constant vector as its only null direction.
    Adding ``11^T / n`` removes the singularity without changing the solution on balanced
    sources (it fixes the reference ``mean(P) = 0``). Sources must sum to zero; an unbalanced
    ``s`` has no solution, and the caller must check it with the residual ``L P - s``.
    """
    n = b.shape[1]
    return jnp.linalg.solve(laplacian(b, g) + jnp.ones((n, n)) / n, s)


def dynamic_step(
    b: jax.Array, g: jax.Array, lam: jax.Array, x: jax.Array, u: jax.Array, dt: float = 1.0
) -> jax.Array:
    """Implicit Euler step ``(I + dt (diag(lam) + L(g))) x_new = x + dt u``.

    The matrix is a symmetric M-matrix, so for any ``dt`` and ``g >= 0`` the step is stable,
    preserves nonnegativity and satisfies ``sum(x_new) + dt sum(lam x_new) = sum(x) + dt sum(u)``.
    """
    n = b.shape[1]
    a = jnp.eye(n, dtype=x.dtype) + dt * (jnp.diag(lam) + laplacian(b, g))
    return jnp.linalg.solve(a, x + dt * u)


def small_world(n: int, k: int, p: float, seed: int) -> np.ndarray:
    """Connected Watts-Strogatz graph (each node linked to ``k`` neighbours, rewired w.p. p)."""
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        pairs = {tuple(sorted((i, (i + d) % n))) for i in range(n) for d in range(1, k // 2 + 1)}
        for e in sorted(pairs):
            if rng.random() < p:
                free = [j for j in range(n) if j != e[0] and tuple(sorted((e[0], j))) not in pairs]
                if free:
                    pairs.remove(e)
                    pairs.add(tuple(sorted((e[0], int(rng.choice(free))))))
        edges = np.array(sorted(pairs), dtype=np.int32)
        if _connected(edges, n):
            return edges
    raise ValueError("no connected graph found")


def sparse_random(n: int, n_edges: int, seed: int) -> np.ndarray:
    """Uniform random simple connected graph with ``n_edges`` edges."""
    rng = np.random.default_rng(seed)
    allp = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int32)
    for _ in range(10000):
        edges = allp[np.sort(rng.choice(len(allp), n_edges, replace=False))]
        if _connected(edges, n):
            return edges
    raise ValueError("no connected graph found")


def _connected(edges: np.ndarray, n: int) -> bool:
    b = incidence(edges, n)
    return bool(np.linalg.eigvalsh(b.T @ b)[1] > 1e-9)
