"""Synthetic cell-ageing generator with known mechanisms (ground truth, NumPy only).

Written independently of the models in :mod:`birn.aging.models`; tests compare the two.

Units: capacities and lithium amounts are fractions of the nominal capacity; time in hours;
temperature in kelvin; currents in C-rate. One cycle = charge at ``I_c`` for ``1/I_c`` h,
discharge at ``I_d`` for ``1/I_d`` h and a rest of ``REST_HOURS``.

State at the start of cycle ``n``: cyclable lithium ``Q``, lithium bound in the SEI ``s``
(including the formation layer ``S0``), dead (plated, isolated) lithium ``D`` and the
oxidizable electrolyte fraction ``E``. Total lithium ``Q + s + D = 1 + S0`` is conserved.

Mechanisms (per-cell multipliers ``m_s, m_p, m_o``; Arrhenius factor
``A(T, Ea) = exp(-Ea / R (1/T - 1/T_REF))``):

1. **SEI growth, diffusion limited** (continuous in time, closed form over a cycle):
   ``ds/dt = k_s A(T, Ea_s) m_s / s``  ->  ``s_next = sqrt(s^2 + 2 k_s A m_s dt)``.
2. **Lithium plating -> dead lithium** (during charge, per cycle):
   ``dD = k_p A(T, Ea_p) m_p I_c^alpha (s / S_REF) Q``. ``Ea_p < 0``: faster when cold;
   the factor ``s / S_REF`` models the SEI resistance raising the anode overpotential.
3. **Electrolyte oxidation** (parasitic, at high potential during charge; no lithium loss):
   ``q = k_o A(T, Ea_o) m_o E / I_c`` and ``E_next = max(E - gamma q, 0)``.

Observations of cycle ``n``: discharge capacity ``Qd = Q - ds - dD`` and the coulombic
inefficiency ``eps = 1 - Qd / Qc`` with charge capacity ``Qc = Q + q``. Optional
unmodelled mechanism (loss of active material, test set only): the measured discharge
capacity becomes ``min(Qd, Q_am(n))`` with ``Q_am(n) = 1 - c_am (n / N)^3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "GAS_CONSTANT",
    "REST_HOURS",
    "S0",
    "S_REF",
    "TRUE_PARAMETERS",
    "T_REF",
    "CellSet",
    "Conditions",
    "add_noise",
    "make_cell_set",
    "simulate_cells",
]

GAS_CONSTANT = 8.314462618  # J / (mol K)
T_REF = 298.15  # K
REST_HOURS = 1.0
S0 = 0.005  # lithium in the formation SEI, fraction of nominal capacity
S_REF = 0.05

TRUE_PARAMETERS = {
    "k_s": 1.2e-6,  # SEI, capacity^2 / h
    "Ea_s": 35.0,  # kJ / mol
    "k_p": 1.0e-4,  # plating, per cycle
    "Ea_p": -45.0,  # kJ / mol (apparent; negative = faster when cold)
    "alpha": 2.0,  # plating order in the charge current
    "k_o": 6.5e-5,  # oxidation, capacity / h
    "Ea_o": 60.0,  # kJ / mol
    "gamma": 8.0,  # electrolyte consumed per unit of oxidation charge
}


def arrhenius(temperature: np.ndarray, ea_kj: float) -> np.ndarray:
    return np.exp(-ea_kj * 1e3 / GAS_CONSTANT * (1.0 / temperature - 1.0 / T_REF))


@dataclass(frozen=True)
class Conditions:
    """Per-cell operating conditions and kinetic multipliers (arrays of shape ``(C,)``)."""

    temperature: np.ndarray  # K
    charge_rate: np.ndarray  # C-rate
    discharge_rate: np.ndarray  # C-rate
    multipliers: np.ndarray  # (C, 3): SEI, plating, oxidation
    lam: np.ndarray | None = None  # (C,) loss-of-active-material coefficient, or None


@dataclass(frozen=True)
class CellSet:
    """Noise-free trajectories of a set of cells (cycles ``1..N``)."""

    conditions: Conditions
    capacity: np.ndarray  # (C, N) measured discharge capacity
    inefficiency: np.ndarray  # (C, N) 1 - CE
    sei: np.ndarray  # (C, N) s at the end of each cycle
    dead: np.ndarray  # (C, N) D at the end of each cycle
    electrolyte: np.ndarray  # (C, N) E at the end of each cycle
    oxidation: np.ndarray  # (C, N) oxidation charge per cycle
    name: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return self.capacity.shape[0]

    def contributions(self) -> dict[str, np.ndarray]:
        """End-of-horizon lithium lost to SEI and to dead lithium, and total oxidation charge."""
        return {
            "lli_sei": self.sei[:, -1] - S0,
            "lli_plating": self.dead[:, -1],
            "oxidation_total": self.oxidation.sum(axis=1),
        }


def simulate_cells(conditions: Conditions, n_cycles: int, params: dict | None = None) -> CellSet:
    """Integrate the mechanisms cycle by cycle (closed form for the SEI)."""
    p = TRUE_PARAMETERS if params is None else params
    t = np.asarray(conditions.temperature, dtype=float)
    ic = np.asarray(conditions.charge_rate, dtype=float)
    idis = np.asarray(conditions.discharge_rate, dtype=float)
    m = np.asarray(conditions.multipliers, dtype=float)
    n_cells = t.shape[0]
    dt = 1.0 / ic + 1.0 / idis + REST_HOURS
    c_sei = p["k_s"] * arrhenius(t, p["Ea_s"]) * m[:, 0]
    c_pl = p["k_p"] * arrhenius(t, p["Ea_p"]) * m[:, 1] * ic ** p["alpha"] / S_REF
    c_ox = p["k_o"] * arrhenius(t, p["Ea_o"]) * m[:, 2] / ic

    q = np.ones(n_cells)
    s = np.full(n_cells, S0)
    d = np.zeros(n_cells)
    e = np.ones(n_cells)
    out = {k: np.zeros((n_cells, n_cycles)) for k in ("Q", "eps", "s", "D", "E", "ox")}
    for n in range(n_cycles):
        s_next = np.sqrt(s * s + 2.0 * c_sei * dt)
        d_sei = s_next - s
        d_dead = c_pl * s * q
        q_ox = c_ox * e
        q_d = q - d_sei - d_dead
        q_c = q + q_ox
        out["Q"][:, n] = q_d
        out["eps"][:, n] = 1.0 - q_d / q_c
        q, s, d = q_d, s_next, d + d_dead
        e = np.maximum(e - p["gamma"] * q_ox, 0.0)
        out["s"][:, n], out["D"][:, n], out["E"][:, n], out["ox"][:, n] = s, d, e, q_ox
    capacity = out["Q"]
    if conditions.lam is not None:
        frac = (np.arange(1, n_cycles + 1) / n_cycles) ** 3
        q_am = 1.0 - np.asarray(conditions.lam)[:, None] * frac[None, :]
        capacity = np.minimum(capacity, q_am)
    return CellSet(conditions, capacity, out["eps"], out["s"], out["D"], out["E"], out["ox"])


def _uniform(rng, low, high, n):
    return rng.uniform(low, high, n)


def make_cell_set(spec: dict, n_cycles: int, seed: int) -> CellSet:
    """Sample cells from a test-set specification and simulate them.

    ``spec`` keys: ``n_cells``; ``temperature_c`` (list of ``[low, high]`` intervals, cells
    split evenly between them); ``charge_rate`` and ``discharge_rate`` (``[low, high]``);
    ``log_multiplier_sd``; optional ``shifted_mechanism`` ("all" or an index list) with
    ``shift_factor`` (cells split evenly between the listed mechanisms; the chosen
    multiplier is multiplied by the factor); optional ``lam`` (``[low, high]``).
    """
    rng = np.random.default_rng(seed)
    n = int(spec["n_cells"])
    intervals = spec["temperature_c"]
    groups = np.array_split(np.arange(n), len(intervals))
    temperature = np.zeros(n)
    for interval, idx in zip(intervals, groups, strict=True):
        temperature[idx] = _uniform(rng, *interval, len(idx)) + 273.15
    charge = _uniform(rng, *spec["charge_rate"], n)
    discharge = _uniform(rng, *spec["discharge_rate"], n)
    multipliers = np.exp(rng.normal(0.0, spec["log_multiplier_sd"], (n, 3)))
    shifted = np.full(n, -1)
    if "shifted_mechanism" in spec:
        mechanisms = spec["shifted_mechanism"]
        groups_m = np.array_split(np.arange(n), len(mechanisms))
        for mech, idx in zip(mechanisms, groups_m, strict=True):
            multipliers[idx, mech] *= spec["shift_factor"]
            shifted[idx] = mech
    lam = _uniform(rng, *spec["lam"], n) if "lam" in spec else None
    conditions = Conditions(temperature, charge, discharge, multipliers, lam)
    cells = simulate_cells(conditions, n_cycles)
    return CellSet(
        conditions,
        cells.capacity,
        cells.inefficiency,
        cells.sei,
        cells.dead,
        cells.electrolyte,
        cells.oxidation,
        name=spec.get("name", ""),
        extra={"shifted_mechanism": shifted},
    )


def add_noise(
    cells: CellSet, sigma_capacity: float, sigma_inefficiency: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Gaussian measurement noise on capacity and on 1 - CE."""
    rng = np.random.default_rng(seed)
    q = cells.capacity + rng.normal(0.0, sigma_capacity, cells.capacity.shape)
    eps = cells.inefficiency + rng.normal(0.0, sigma_inefficiency, cells.inefficiency.shape)
    return q, eps
