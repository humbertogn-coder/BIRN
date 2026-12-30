"""Permanent removal of computational compartments, defined once for every model family.

A *unit* is the smallest compartment whose loss removes a node together with every connection
incident to it:

* Physarum: a node and its incident conductances;
* Hebbian: a hidden unit with its row and column of the trace;
* GRU / LSTM: one hidden coordinate (and its cell);
* fast-weight programmer: one row (output unit) or one column (key unit) of the memory.

``masked_step`` multiplies the state by the mask before and after every step and masks the
features, so a removed unit cannot influence anything afterwards.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["apply_mask", "lesion_report", "masked_step", "n_units", "state_mask", "unit_masks"]


def n_units(family: str, state: dict) -> int:
    if family == "fwp":
        return int(sum(state["D"].shape[-2:]))
    return int(state["x"].shape[-1])


def state_mask(family: str, unit: jax.Array, edges=None, state=None) -> dict:
    """Mask of every state array for a unit mask (1 = alive)."""
    if family == "physarum":
        return {"x": unit, "D": unit[edges[:, 0]] * unit[edges[:, 1]]}
    if family == "hebbian":
        return {"x": unit, "D": jnp.outer(unit, unit)}
    if family == "gru":
        return {"x": unit}
    if family == "lstm":
        return {"x": unit, "c": unit}
    if family == "fwp":
        m = state["D"].shape[-2]
        return {"x": unit[:m], "D": jnp.outer(unit[:m], unit[m:])}
    raise ValueError(family)


def apply_mask(state: dict, mask: dict) -> dict:
    return {k: v * mask[k] if k in mask else v for k, v in state.items()}


def masked_step(step):
    """``step(params, state, u)`` -> ``f(params, state, u, mask)`` with dead units silenced."""

    def f(p, s, u, mask):
        out, feat = step(p, apply_mask(s, mask), u)
        out = apply_mask(out, mask)
        return out, feat * mask["x"]

    return f


def unit_masks(rng, n: int, k: int, count: int) -> np.ndarray:
    """Distinct masks with ``k`` of ``n`` units removed; all of them if there are <= count."""
    from itertools import combinations
    from math import comb

    if comb(n, k) <= count:
        combos = list(combinations(range(n), k))
    else:
        seen = set()
        while len(seen) < count:
            seen.add(tuple(sorted(rng.choice(n, k, replace=False).tolist())))
        combos = sorted(seen)
    out = np.ones((len(combos), n), np.float32)
    for i, c in enumerate(combos):
        out[i, list(c)] = 0.0
    return out


def lesion_report(family, unit, edges=None, state=None) -> dict:
    """Fractions of units, dynamic states and dynamic connections removed by one mask."""
    m = state_mask(family, jnp.asarray(unit), edges, state)
    tot = sum(int(np.size(v)) for k, v in m.items() if not (family == "fwp" and k == "x"))
    dead = sum(
        float(np.sum(1 - np.asarray(v))) for k, v in m.items() if not (family == "fwp" and k == "x")
    )
    conn = float(np.mean(1 - np.asarray(m["D"]))) if "D" in m else float("nan")
    return {"units": float(np.mean(1 - unit)), "states": dead / tot, "connections": conn}
