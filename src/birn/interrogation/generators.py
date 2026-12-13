"""Virtual batteries for the interrogation study (ground truth, NumPy only).

Written independently of :mod:`birn.interrogation.models`; tests compare the two.

A *world* is one virtual battery type: global kinetic constants, which mechanisms are
active, and the rate laws. A *campaign* runs ``B`` cells of that world, each under its own
protocol (schedule): ``N_CYCLES = 200`` cycles in ``SEGMENTS = 4`` segments of 50 cycles;
in each segment the temperature and the charge rate take one of 3 x 3 levels; the
discharge rate is fixed. Each cell has its own multipliers on the three base rate
constants (log-normal, sd ``CELL_SD``), fixed per world and cell index so that strategies
are compared on the same cells.

World kinds:

* ``known``: the mechanisms of ``aging-physics-v1`` with four nested hypotheses, plating
  on/off x crosstalk on/off (crosstalk: a fraction ``phi`` of the oxidation charge comes
  back to the anode and consumes lithium). The candidate models contain the truth.
* ``partial``: same species, different rate laws (SEI with mixed reaction/diffusion control
  ``ds/dt = c / (s + delta)``, plating with a soft current threshold, oxidation second order
  in the electrolyte). Every candidate model is mis-specified.
* ``unknown``: ``known`` with plating and no crosstalk, plus a lithium loss that none of the
  candidates contains (time-based, activation energy 90-110 kJ/mol, negligible at room
  temperature and large when hot).
"""

from __future__ import annotations

import itertools

import numpy as np

from birn.aging.generator import GAS_CONSTANT, REST_HOURS, S0, S_REF, T_REF

__all__ = [
    "CELL_SD",
    "DISCHARGE_RATE",
    "HYPOTHESES",
    "LEVELS",
    "MAX_CELLS",
    "N_CYCLES",
    "SEGMENTS",
    "SEGMENT_LENGTH",
    "TARGETS",
    "TARGET_CYCLES",
    "WORLD_PRIOR",
    "all_level_sequences",
    "cell_multipliers",
    "sample_world",
    "schedule_from_levels",
    "simulate",
    "target_schedules",
]

SEGMENTS = 4
SEGMENT_LENGTH = 50
N_CYCLES = SEGMENTS * SEGMENT_LENGTH
TEMPERATURES_C = (10.0, 25.0, 40.0)
CHARGE_RATES = (0.3, 0.65, 1.0)
LEVELS = tuple(itertools.product(TEMPERATURES_C, CHARGE_RATES))  # 9 (T, I_c) levels
DISCHARGE_RATE = 0.75
CELL_SD = 0.2
MAX_CELLS = 16
TARGETS = ((0.0, 0.65), (50.0, 0.65), (25.0, 1.5), (10.0, 1.0))  # held-out (T C, I_c)
TARGET_CYCLES = 600
HYPOTHESES = {
    "base": {"plating": True, "crosstalk": False},
    "no_plating": {"plating": False, "crosstalk": False},
    "crosstalk": {"plating": True, "crosstalk": True},
    "crosstalk_no_plating": {"plating": False, "crosstalk": True},
}

# World prior, in the parameterisation used by the models (activation energies / 50 kJ/mol).
# ("normal", mean, sd) or ("uniform", low, high). The candidate models use Gaussian priors
# with the same mean and standard deviation.
WORLD_PRIOR = {
    "log_ks": ("normal", float(np.log(1.2e-6)), 0.5),
    "Ea_s": ("uniform", 20.0 / 50, 60.0 / 50),
    "log_kp": ("normal", float(np.log(1e-4)), 0.5),  # plating rate uses s / S_REF
    "Ea_p": ("uniform", -70.0 / 50, -20.0 / 50),
    "alpha": ("uniform", 1.0, 3.0),
    "log_ko": ("normal", float(np.log(6.5e-5)), 0.5),
    "Ea_o": ("uniform", 40.0 / 50, 80.0 / 50),
    "log_gamma": ("uniform", float(np.log(3.0)), float(np.log(15.0))),
    "logit_phi": ("uniform", float(np.log(0.3 / 0.7)), float(np.log(0.8 / 0.2))),
}
EXTRA_PRIOR = {  # generator-only parameters
    "delta": ("uniform", 0.02, 0.04),
    "threshold": ("uniform", 0.5, 0.7),
    "log_kx": ("normal", float(np.log(5e-6)), 0.3),
    "Ea_x": ("uniform", 90.0 / 50, 110.0 / 50),
}


def _draw(rng, spec):
    kind, a, b = spec
    return float(rng.normal(a, b) if kind == "normal" else rng.uniform(a, b))


def arrhenius(temperature_k, ea_units):
    return np.exp(-ea_units * 50e3 / GAS_CONSTANT * (1.0 / temperature_k - 1.0 / T_REF))


def all_level_sequences() -> np.ndarray:
    """All 9**4 = 6561 level sequences, shape (6561, SEGMENTS)."""
    return np.array(list(itertools.product(range(len(LEVELS)), repeat=SEGMENTS)))


def schedule_from_levels(levels) -> np.ndarray:
    """``levels`` (B, SEGMENTS) of indices into ``LEVELS`` -> schedules (B, N_CYCLES, 3):
    temperature [K], charge rate, discharge rate per cycle."""
    levels = np.atleast_2d(np.asarray(levels, dtype=int))
    table = np.array([[t + 273.15, i, DISCHARGE_RATE] for t, i in LEVELS])
    per_segment = table[levels]  # (B, SEGMENTS, 3)
    return np.repeat(per_segment, SEGMENT_LENGTH, axis=1)


def target_schedules() -> np.ndarray:
    """Held-out constant conditions, shape (len(TARGETS), TARGET_CYCLES, 3)."""
    rows = [[t + 273.15, i, DISCHARGE_RATE] for t, i in TARGETS]
    return np.repeat(np.array(rows)[:, None, :], TARGET_CYCLES, axis=1)


def sample_world(kind: str, seed: int, hypothesis: str | None = None) -> dict:
    """Draw one virtual battery type. ``hypothesis`` (``known`` only) is a key of
    ``HYPOTHESES``; ``partial`` and ``unknown`` worlds have plating and no crosstalk."""
    rng = np.random.default_rng(seed)
    params = {name: _draw(rng, spec) for name, spec in WORLD_PRIOR.items()}
    extra = {name: _draw(rng, spec) for name, spec in EXTRA_PRIOR.items()}
    if kind == "known":
        switches = HYPOTHESES[hypothesis]
    elif kind in ("partial", "unknown"):
        switches = HYPOTHESES["base"]
        hypothesis = None
    else:
        raise ValueError(kind)
    return {
        "kind": kind,
        "hypothesis": hypothesis,
        **switches,
        "params": params,
        "extra": extra,
        "seed": seed,
    }


def cell_multipliers(world_seed: int, n_cells: int) -> np.ndarray:
    """Per-cell multipliers (SEI, plating, oxidation), fixed per world and cell index
    (at most ``MAX_CELLS``), so that every strategy is evaluated on the same cells."""
    if n_cells > MAX_CELLS:
        raise ValueError(f"at most {MAX_CELLS} cells")
    rng = np.random.default_rng(10_000 + world_seed)
    return np.exp(rng.normal(0.0, CELL_SD, (MAX_CELLS, 3)))[:n_cells]


def simulate(world: dict, schedules: np.ndarray, multipliers: np.ndarray | None = None) -> dict:
    """Noise-free trajectories (B, N) of capacity ``Q`` and inefficiency ``eps`` plus states."""
    p, x = world["params"], world["extra"]
    kind = world["kind"]
    sched = np.asarray(schedules, dtype=float)
    n_cells, n_cycles = sched.shape[0], sched.shape[1]
    m = np.ones((n_cells, 3)) if multipliers is None else np.asarray(multipliers, dtype=float)
    q = np.ones(n_cells)
    s = np.full(n_cells, S0)
    dead = np.zeros(n_cells)
    e = np.ones(n_cells)
    gamma = np.exp(p["log_gamma"])
    phi = 1.0 / (1.0 + np.exp(-p["logit_phi"]))
    out = {k: np.zeros((n_cells, n_cycles)) for k in ("Q", "eps", "s", "D", "ox", "extra")}
    for n in range(n_cycles):
        t, ic, idis = sched[:, n, 0], sched[:, n, 1], sched[:, n, 2]
        dt = 1.0 / ic + 1.0 / idis + REST_HOURS
        c_s = np.exp(p["log_ks"]) * arrhenius(t, p["Ea_s"]) * m[:, 0]
        if kind == "partial":
            shifted = s + x["delta"]
            d_sei = np.sqrt(shifted**2 + 2.0 * c_s * dt) - shifted
        else:
            d_sei = np.sqrt(s * s + 2.0 * c_s * dt) - s
        d_dead = np.zeros(n_cells)
        if world["plating"]:
            if kind == "partial":
                width = 0.1
                g = np.log1p(np.exp((ic - x["threshold"]) / width)) / np.log1p(
                    np.exp((1.0 - x["threshold"]) / width)
                )
            else:
                g = ic ** p["alpha"]
            d_dead = np.exp(p["log_kp"]) * arrhenius(t, p["Ea_p"]) * m[:, 1] * g * (s / S_REF) * q
        order = 2.0 if kind == "partial" else 1.0
        q_ox = np.exp(p["log_ko"]) * arrhenius(t, p["Ea_o"]) * m[:, 2] * e**order / ic
        d_cross = phi * q_ox if world["crosstalk"] else np.zeros(n_cells)
        d_extra = np.zeros(n_cells)
        if kind == "unknown":
            d_extra = np.exp(x["log_kx"]) * arrhenius(t, x["Ea_x"]) * dt
        loss = np.minimum(d_sei + d_dead + d_cross + d_extra, q)
        q_d = q - loss
        out["Q"][:, n] = q_d
        out["eps"][:, n] = (loss + q_ox) / (q + q_ox)
        q, s, dead = q_d, s + d_sei, dead + d_dead
        e = np.maximum(e - gamma * q_ox, 0.0)
        out["s"][:, n], out["D"][:, n], out["ox"][:, n] = s, dead, q_ox
        out["extra"][:, n] = d_extra
    return out
