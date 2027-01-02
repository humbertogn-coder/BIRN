"""Synthetic lithium-metal plating/stripping cells (NumPy only; independent of BIRN models).

A deliberately *non-mass-action*, discrete per-cycle mechanism used to generate coulombic
efficiency (CE) trajectories for the BIRN-Physics go/no-go experiment. It is a toy model
for method testing, not a validated description of any real cell.

Per cycle ``n`` at normalized current density ``j`` (plated capacity normalized to 1)::

    crack   = 1 - exp(-crack0 * j**1.3)                 fraction of passivated surface re-exposed
    bare    = (1 - theta) + theta * crack               bare-surface fraction
    q_sei   = a_sei * bare * sqrt(e) / (1 + s / s0)     SEI charge (thickness-limited)
    q_dead  = a_dead * j**1.5 * (1 + fb * d / (d + d0)) * (1 + dryout * (1 - e)**2)
    q_rec   = recovery * d * e                          reconnected dead lithium (needs electrolyte)
    CE_n    = 1 - (q_sei + q_dead - q_rec) + noise
    s += q_sei;  d += q_dead - q_rec;  e -= kappa * (q_sei + 0.5 * q_dead)  (floored)
    theta   = 1 - bare * (1 - passivation)

States: passivated fraction ``theta``, cumulative SEI ``s``, dead-lithium inventory ``d``,
remaining electrolyte fraction ``e``. Cell-to-cell variability multiplies the rate-like
parameters by independent log-normal factors.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

__all__ = ["CellData", "LiMetalMechanism", "simulate_cell", "simulate_cells"]

_VARIED = ("a_sei", "s0", "crack0", "a_dead", "recovery", "kappa")


@dataclass(frozen=True)
class LiMetalMechanism:
    a_sei: float = 0.09
    s0: float = 0.6
    passivation: float = 0.22
    crack0: float = 0.08
    a_dead: float = 0.003
    dead_feedback: float = 1.5
    d0: float = 0.2
    recovery: float = 0.03
    kappa: float = 0.22
    dryout: float = 10.0
    e_floor: float = 0.02
    noise: float = 0.0015
    cell_sigma: float = 0.15


@dataclass(frozen=True)
class CellData:
    """CE and hidden states for a set of cells; arrays are ``(n_cells, n_cycles)``."""

    current: np.ndarray  # (n_cells,)
    ce: np.ndarray
    sei: np.ndarray
    dead: np.ndarray
    electrolyte: np.ndarray


def simulate_cell(mechanism: LiMetalMechanism, j: float, n_cycles: int, rng) -> dict:
    """One cell: draws its parameter multipliers and measurement noise from ``rng``."""
    p = {f.name: getattr(mechanism, f.name) for f in fields(mechanism)}
    for name in _VARIED:
        p[name] *= float(np.exp(mechanism.cell_sigma * rng.standard_normal()))
    theta, s, d, e = 0.0, 0.0, 0.0, 1.0
    out = {k: np.zeros(n_cycles) for k in ("ce", "sei", "dead", "electrolyte")}
    for n in range(n_cycles):
        crack = 1.0 - np.exp(-p["crack0"] * j**1.3)
        bare = (1.0 - theta) + theta * crack
        q_sei = p["a_sei"] * bare * np.sqrt(e) / (1.0 + s / p["s0"])
        q_dead = (
            p["a_dead"]
            * j**1.5
            * (1.0 + p["dead_feedback"] * d / (d + p["d0"]))
            * (1.0 + p["dryout"] * (1.0 - e) ** 2)
        )
        q_rec = p["recovery"] * d * e
        out["ce"][n] = 1.0 - (q_sei + q_dead - q_rec)
        s += q_sei
        d += q_dead - q_rec
        e = max(e - p["kappa"] * (q_sei + 0.5 * q_dead), p["e_floor"])
        theta = 1.0 - bare * (1.0 - p["passivation"])
        out["sei"][n], out["dead"][n], out["electrolyte"][n] = s, d, e
    out["ce"] = out["ce"] + p["noise"] * rng.standard_normal(n_cycles)
    return out


def simulate_cells(mechanism: LiMetalMechanism, currents, n_cycles: int, seed: int) -> CellData:
    """Simulate one cell per entry of ``currents`` (deterministic for a given ``seed``)."""
    rng = np.random.default_rng(seed)
    currents = np.asarray(currents, dtype=float)
    cells = [simulate_cell(mechanism, float(j), n_cycles, rng) for j in currents]
    stack = {k: np.stack([c[k] for c in cells]) for k in cells[0]}
    return CellData(currents, stack["ce"], stack["sei"], stack["dead"], stack["electrolyte"])
