"""Data handling for forecast-v1: load simulated cells, add measurement noise, build the
event table shared by the sequence models, and define the forecasting targets.

Units: capacities are fractions of the nominal 5 Ah. A cell's history is a sequence of
``N_EVENTS`` events: RPT0, then for each segment a settling rest, ``SEGMENT_CYCLES`` cycles and
an RPT. The early window (what a forecaster sees) is RPT0, segment 1 and RPT1
(``EARLY_EVENTS`` events). Targets are the discharge capacities of cycles 51-250 except the
first cycle of each segment (it follows a 25 C charge in the RPT), and the RPT capacities 2-5.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NOMINAL_AH = 5.0
SEGMENTS = 5
SEGMENT_CYCLES = 50
N_CYCLES = SEGMENTS * SEGMENT_CYCLES
EARLY_CYCLES = 50
DISCHARGE_RATE = 0.5
RPT_HOURS = 32.0
CV_HOURS = 0.5
# event columns
EV_T, EV_I, EV_H, EV_CYC, EV_RPT, EV_N, EV_FIRST, EV_SEG = range(8)
N_EVENTS = 1 + SEGMENTS * (SEGMENT_CYCLES + 2)
EARLY_EVENTS = 1 + (SEGMENT_CYCLES + 2)


def events(temps, rates) -> np.ndarray:
    rows = [[298.15, 0.3, RPT_HOURS, 0, 1, -1, 0, -1]]
    n = 0
    for seg in range(SEGMENTS):
        t, r = float(temps[seg]), float(rates[seg])
        rows.append([t + 273.15, 0.0, 0.5, 0, 0, -1, 0, seg])
        for k in range(SEGMENT_CYCLES):
            hours = 1.0 / DISCHARGE_RATE + 1.0 / r + CV_HOURS
            rows.append([t + 273.15, r, hours, 1, 0, n, int(k == 0), seg])
            n += 1
        rows.append([298.15, 0.3, RPT_HOURS, 0, 1, -1, 0, seg])
    return np.array(rows, dtype=float)


def _layout():
    ev = events([25.0] * SEGMENTS, [0.5] * SEGMENTS)
    cyc = np.flatnonzero(ev[:, EV_CYC] > 0)
    rpt = np.flatnonzero(ev[:, EV_RPT] > 0)
    return cyc, rpt


CYC_EVENTS, RPT_EVENTS = _layout()  # event index of every cycle (250) and RPT (6)
CYCLE_SEG = np.arange(N_CYCLES) // SEGMENT_CYCLES
FIRST_OF_SEG = np.arange(N_CYCLES) % SEGMENT_CYCLES == 0
# inefficiency of cycle n uses discharge n+1: defined when n+1 is in the same segment
EPS_CYCLES = np.array(
    [n for n in range(N_CYCLES - 1) if (n + 1) % SEGMENT_CYCLES != 0 and not FIRST_OF_SEG[n]]
)
EARLY_Q = np.array([n for n in range(EARLY_CYCLES) if not FIRST_OF_SEG[n]])
EARLY_EPS = EPS_CYCLES[EPS_CYCLES < EARLY_CYCLES - 1]
TARGET_Q = np.array([n for n in range(EARLY_CYCLES, N_CYCLES) if not FIRST_OF_SEG[n]])
EARLY_RPT = np.array([0, 1])
TARGET_RPT = np.array([2, 3, 4, 5])


def load_cell(path: Path) -> dict | None:
    z = np.load(path)
    if bool(z["failed"]) or not bool(z["complete"]):
        return None
    cell = json.loads(str(z["cell"]))
    qd = np.asarray(z["qd"]) / NOMINAL_AH
    qc = np.asarray(z["qc"]) / NOMINAL_AH
    eps = np.full(N_CYCLES, np.nan)
    eps[:-1] = 1.0 - qd[1:] / qc[:-1]
    return {
        "seed": cell["seed"],
        "kind": cell["kind"],
        "params": cell["params"],
        "temps": np.asarray(cell["temperatures_c"]),
        "rates": np.asarray(cell["charge_rates"]),
        "q": qd,
        "eps": eps,
        "rpt": np.asarray(z["rpt_capacity"]) / NOMINAL_AH,
        "rpt_q_grid": np.asarray(z["rpt_q_grid"]),
        "rpt_voltage": np.asarray(z["rpt_voltage"]),
        "truth_lli": np.asarray(z["rpt_lli"]) / 100.0,
        "truth_lam_ne": np.asarray(z["rpt_lam_ne"]) / 100.0,
        "truth_plating_ah": np.asarray(z["rpt_plating_ah"]),
    }


def load_split(root: Path, split: str) -> tuple[list[dict], list[int]]:
    """Complete cells of a split, and the seeds of failed or incomplete simulations."""
    cells, dropped = [], []
    for p in sorted((root / split).glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        c = load_cell(p)
        if c is None:
            dropped.append(int(p.stem))
        else:
            cells.append(c)
    return cells, dropped


def add_noise(cell: dict, noise: dict, seed: int) -> dict:
    """Measured version of a cell (noise fixed by ``seed``); the clean arrays are kept."""
    rng = np.random.default_rng(seed)
    out = dict(cell)
    sq = noise["capacity_ah"] / NOMINAL_AH
    out["q_obs"] = cell["q"] + rng.normal(0.0, sq, cell["q"].shape)
    out["eps_obs"] = cell["eps"] + rng.normal(0.0, noise["inefficiency"], cell["eps"].shape)
    out["rpt_obs"] = cell["rpt"] + rng.normal(0.0, sq, cell["rpt"].shape)
    # Drawn last so that the capacity and inefficiency noise of forecast-v1 is unchanged.
    if "rpt_voltage" in cell:
        out["rpt_v_obs"] = cell["rpt_voltage"] + rng.normal(
            0.0, noise.get("voltage_v", 0.0), cell["rpt_voltage"].shape
        )
    return out


def stack(cells: list[dict]) -> dict:
    """Arrays for a list of measured cells (B, ...)."""
    out = {
        "events": np.stack([events(c["temps"], c["rates"]) for c in cells]),
        "q": np.stack([c["q_obs"] for c in cells]),
        "eps": np.stack([np.nan_to_num(c["eps_obs"]) for c in cells]),
        "rpt": np.stack([c["rpt_obs"] for c in cells]),
        "q_true": np.stack([c["q"] for c in cells]),
        "rpt_true": np.stack([c["rpt"] for c in cells]),
        "temps": np.stack([c["temps"] for c in cells]),
        "rates": np.stack([c["rates"] for c in cells]),
    }
    if all("rpt_voltage" in c for c in cells):
        out["rpt_grid"] = np.stack([c["rpt_q_grid"] for c in cells])
        out["rpt_v"] = np.stack([c.get("rpt_v_obs", c["rpt_voltage"]) for c in cells])
    return out


def forecast_errors(q_pred: np.ndarray, q_true: np.ndarray, rpt_pred=None, rpt_true=None):
    """Per-cell errors in percent of nominal capacity."""
    e = 100.0 * (q_pred[:, TARGET_Q] - q_true[:, TARGET_Q])
    out = {
        "rmse": np.sqrt(np.mean(e**2, axis=1)),
        "end_abs": np.abs(e[:, -1]),
        "mae": np.mean(np.abs(e), axis=1),
    }
    if rpt_pred is not None:
        er = 100.0 * (rpt_pred[:, TARGET_RPT] - rpt_true[:, TARGET_RPT])
        out["rpt_rmse"] = np.sqrt(np.mean(er**2, axis=1))
    return out
