"""Edge-list builders and validation for compartment graphs.

Edges are integer arrays of shape ``(E, 2)``.

* **Undirected** edges (passive membrane exchange) are unordered pairs stored as
  ``(i, j)`` with ``i < j``; each physical membrane appears exactly once.
* **Directed** edges (one-way transport ``i -> j``) are ordered pairs ``(source, target)``.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = [
    "bidirectional",
    "chain",
    "complete",
    "no_edges",
    "ring",
    "star",
    "validate_edges",
]


def validate_edges(edges: object, n_compartments: int, *, directed: bool) -> np.ndarray:
    """Return a validated, read-only ``(E, 2)`` int64 edge array.

    Raises ``ValueError`` for out-of-range indices, self-loops or duplicate edges. Undirected
    pairs are canonicalized to ``(min, max)`` before the duplicate check.
    """
    if n_compartments < 1:
        raise ValueError("n_compartments must be >= 1.")
    array = np.asarray(edges if edges is not None else np.empty((0, 2)), dtype=np.int64)
    if array.size == 0:
        array = np.empty((0, 2), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"Edges must have shape (E, 2), got {array.shape}.")
    if np.any(array < 0) or np.any(array >= n_compartments):
        raise ValueError(f"Edge indices must lie in [0, {n_compartments}).")
    if np.any(array[:, 0] == array[:, 1]):
        raise ValueError("Self-loops are not allowed.")
    if not directed:
        array = np.sort(array, axis=1)
    if len({tuple(e) for e in array.tolist()}) != array.shape[0]:
        kind = "directed" if directed else "undirected"
        raise ValueError(f"Duplicate {kind} edges are not allowed.")
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _finish(pairs: list[tuple[int, int]], n: int, directed: bool) -> np.ndarray:
    return validate_edges(np.array(pairs, dtype=np.int64).reshape(-1, 2), n, directed=directed)


def no_edges(n: int) -> np.ndarray:
    """Disconnected compartments (control topology)."""
    return validate_edges(None, n, directed=False)


def chain(n: int, *, directed: bool = False) -> np.ndarray:
    """Serial chain ``0 - 1 - ... - (n-1)``; directed edges point downstream."""
    return _finish([(i, i + 1) for i in range(n - 1)], n, directed)


def ring(n: int, *, directed: bool = False) -> np.ndarray:
    """Closed ring. For ``n = 2`` the undirected ring has a single membrane."""
    pairs = [(i, (i + 1) % n) for i in range(n)] if n > 1 else []
    if not directed:
        pairs = sorted({tuple(sorted(p)) for p in pairs})
    return _finish(pairs, n, directed)


def star(n: int, *, hub: int = 0, directed: bool = False) -> np.ndarray:
    """Star around ``hub``; directed edges point from the hub to the leaves."""
    if not 0 <= hub < n:
        raise ValueError("hub must be a valid compartment index.")
    return _finish([(hub, i) for i in range(n) if i != hub], n, directed)


def complete(n: int, *, directed: bool = False) -> np.ndarray:
    """All pairs (undirected) or all ordered pairs (directed)."""
    pairs = (
        list(itertools.permutations(range(n), 2))
        if directed
        else list(itertools.combinations(range(n), 2))
    )
    return _finish(pairs, n, directed)


def bidirectional(directed_edges: np.ndarray, n: int) -> np.ndarray:
    """Add the reverse of every directed edge (each with its own conductance)."""
    edges = np.asarray(directed_edges, dtype=np.int64).reshape(-1, 2)
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    unique = sorted({tuple(e) for e in both.tolist()})
    return _finish(unique, n, True)
