"""Reduced ageing models for criticism-v1 (JAX), on the event sequence of a cell.

A cell's history is a sequence of *events*: reference tests (RPT), 30-minute settling rests
and cycles (``events_for_levels``). All quantities are fractions of the nominal capacity.

Textbook model (SEI only; the in-family PyBaMM worlds are SEI-only)::

    SEI  s' = sqrt(s^2 + 2 k_s m A(T, Ea_s) dt),   dL = s' - s
    observations: discharge capacity q_n = c_T - L,  inefficiency eps_n = dL_{n+1} / q_n,
                  RPT capacity c_rpt - L,  voltage-curve diagnostics LLI = kappa (L - L_0),
                  LAM_NE = o_ne, LAM_PE = o_pe after the first RPT.

``c_T`` are fresh discharge capacities at the three segment temperatures (nuisance), ``m`` a
per-cell latent multiplier. (Calibration, D-0043: PyBaMM's plating worlds were not captured by
a textbook plating law, so plating is treated as a missing mechanism, not as a hypothesis.)

Relaxed model (BIRN-Physics style: a reaction network with learned kinetics): SEI growth
``k A s^a I^b q^c`` with free orders (prior sd 0.5 around a = -1, b = c = 0; c >= 0) plus one
generic extra lithium-consuming reaction ``P' : dP = k_g A(T, Ea_g) I_c^beta P^d`` per charge
(free rate constant, activation energy of either sign, current order and self-order).

Extension library (generic candidate missing mechanisms with linear amplitudes, used for
the criticism design and for localisation; none is a PyBaMM mechanism):

* ``E0`` constant extra lithium loss per cycle;
* ``E1`` current-driven loss accelerating with cycle count, ``I_c (n / 100)``;
* ``E2`` hot calendar loss, ``A(T, +80 kJ/mol) dt``;
* ``E3`` resistance growth: discharge capacity reduced by ``(n / 100) w_T`` with
  ``w = (1, 0.4, 0.2)`` at 10/25/40 C (no lithium loss);
* ``E4`` negative-electrode active-material loss ``sum I_c / 100`` (voltage diagnostics only);
* ``E5`` cold loss per cycle ``A(T, -50 kJ/mol)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from birn.aging.generator import GAS_CONSTANT, T_REF

jax.config.update("jax_enable_x64", True)

SEGMENTS = 4
SEGMENT_CYCLES = 25
TEMPS = (10.0, 25.0, 40.0)
RATES = (0.3, 0.65, 1.0)
LEVELS = tuple((t, r) for t in TEMPS for r in RATES)
N_CYCLES = SEGMENTS * SEGMENT_CYCLES
RPT_HOURS = 32.0
CYCLE_CV_HOURS = 0.5
DISCHARGE_RATE = 0.5

# event columns: temperature K, charge rate, hours, is_cycle, is_rpt, temperature level,
# cycle index (-1 if not a cycle), RPT index (-1 if not an RPT)
EV_T, EV_I, EV_H, EV_CYC, EV_RPT, EV_LEVEL, EV_N, EV_K = range(8)

PARAM_NAMES = ("log_ks", "Ea_s", "log_s0", "c10", "c25", "c40", "c_rpt", "kappa", "o_ne", "o_pe")
EA_UNIT = 50.0  # activation energies stored as Ea / 50 kJ/mol
N_LATENT = 1
LATENT_SD = 0.2
PRIOR = {  # Gaussian (mean, sd); widths fixed in calibration (D-0043)
    "log_ks": (np.log(5e-8), 2.0),
    "Ea_s": (40.0 / EA_UNIT, 20.0 / EA_UNIT),
    "log_s0": (np.log(1e-3), 1.5),
    "c10": (1.0, 0.05),
    "c25": (1.0, 0.05),
    "c40": (1.0, 0.05),
    "c_rpt": (1.01, 0.05),
    "kappa": (1.0, 0.5),
    "o_ne": (0.0, 0.005),
    "o_pe": (0.0, 0.005),
}
# relaxed model: SEI orders (a, b, c) and the generic channel (log_kg, Ea_g, beta, d)
RELAX_NAMES = ("a", "b", "c", "log_kg", "Ea_g", "beta", "d")
RELAX_MEAN = np.array([-1.0, 0.0, 0.0, np.log(1e-8), 0.0, 0.0, -1.0])
RELAX_SD = np.array([0.5, 0.5, 0.5, 3.0, 40.0 / EA_UNIT, 1.0, 1.0])
P_INIT = 1e-4
EXTENSIONS = ("E0", "E1", "E2", "E3", "E4", "E5")
EXT_SD = {"E0": 1e-4, "E1": 1e-4, "E2": 1e-5, "E3": 5e-3, "E4": 5e-3, "E5": 1e-4}
DIAG_ONLY = ("E4",)
_E3_WEIGHT = np.array([1.0, 0.4, 0.2])
_EA = EA_UNIT * 1e3 / GAS_CONSTANT


def prior_arrays():
    mean = np.array([PRIOR[n][0] for n in PARAM_NAMES])
    sd = np.array([PRIOR[n][1] for n in PARAM_NAMES])
    return mean, sd


def events_for_levels(levels) -> np.ndarray:
    """Event table (n_events, 8) of one cell with 4 segment levels (indices into LEVELS)."""
    rows = [[298.15, 0.3, RPT_HOURS, 0, 1, 1, -1, 0]]
    n = 0
    for seg, k in enumerate(levels):
        temp, rate = LEVELS[int(k)]
        lvl = TEMPS.index(temp)
        rows.append([temp + 273.15, 0.0, 0.5, 0, 0, lvl, -1, -1])
        for _ in range(SEGMENT_CYCLES):
            hours = 1.0 / DISCHARGE_RATE + 1.0 / rate + CYCLE_CV_HOURS
            rows.append([temp + 273.15, rate, hours, 1, 0, lvl, n, -1])
            n += 1
        rows.append([298.15, 0.3, RPT_HOURS, 0, 1, 1, -1, seg + 1])
    return np.array(rows, dtype=float)


def _layout():
    ev = events_for_levels([4] * SEGMENTS)
    cyc = np.flatnonzero(ev[:, EV_CYC] > 0)
    rpt = np.flatnonzero(ev[:, EV_RPT] > 0)
    last = SEGMENT_CYCLES - 1
    ineff = np.array([c for i, c in enumerate(cyc) if i % SEGMENT_CYCLES != last])
    nxt = np.array([cyc[i + 1] for i in range(len(cyc)) if i % SEGMENT_CYCLES != last])
    # the first cycle of a segment follows a charge at 25 C (RPT) and is not used
    q_idx = np.array([c for i, c in enumerate(cyc) if i % SEGMENT_CYCLES != 0])
    return q_idx, rpt, ineff, nxt


# the event layout is identical for every protocol: static indices
Q_IDX, RPT_IDX, INEFF_IDX, NEXT_IDX = _layout()
Q_CYCLES = np.array([i for i in range(N_CYCLES) if i % SEGMENT_CYCLES != 0])


def events_for_target(temp_c: float, rate: float, n_cycles: int) -> np.ndarray:
    hours = 1.0 / DISCHARGE_RATE + 1.0 / rate + CYCLE_CV_HOURS
    lvl = 1
    return np.array([[temp_c + 273.15, rate, hours, 1, 0, lvl, i, -1] for i in range(n_cycles)])


def _arr(t, ea):
    return jnp.exp(-ea * _EA * (1.0 / t - 1.0 / T_REF))


def _arr_kj(t, ea_kj):
    return jnp.exp(-ea_kj * 1e3 / GAS_CONSTANT * (1.0 / t - 1.0 / T_REF))


def simulate(theta, z, events, *, relax=None, ext=None, ext_on=None):
    """Simulate cells. ``theta`` (10,), ``z`` (B, 1), ``events`` (B, E, 8). ``relax``: 7
    values (a, b, c, log_kg, Ea_g, beta, d) or None; ``ext``: 6 amplitudes with the static
    boolean mask ``ext_on``. Returns per-event arrays (B, E): ``L``, ``dL``, ``q``, ``lam``."""
    th = theta
    ks, ea_s, s0 = jnp.exp(th[0]), th[1], jnp.exp(th[2])
    caps = jnp.stack([th[3], th[4], th[5]])
    on = (False,) * len(EXTENSIONS) if ext_on is None else tuple(ext_on)
    amp = jnp.zeros(len(EXTENSIONS)) if ext is None else ext

    def one_cell(zc, ev):
        def body(state, e):
            L, s, P, lam, ic_sum = state
            t, ic, hours, is_cyc = e[EV_T], e[EV_I], e[EV_H], e[EV_CYC]
            n = jnp.maximum(e[EV_N], 0.0)
            q_now = jnp.maximum(1.0 - L, 1e-3)
            ic_safe = jnp.where(ic > 0, ic, 1.0)
            rate_s = ks * jnp.exp(zc[0]) * _arr(t, ea_s)
            if relax is None:
                s_new = jnp.sqrt(s * s + 2.0 * rate_s * hours)
                P_new = P
            else:
                drive = rate_s * ic_safe ** relax[1] * q_now ** relax[2]
                pw = 1.0 - relax[0]
                s_new = (s**pw + pw * drive * hours) ** (1.0 / pw)
                n_charges = jnp.where(e[EV_RPT] > 0, 2.0, is_cyc)
                g = jnp.exp(relax[3]) * _arr(t, relax[4]) * ic_safe ** relax[5] * n_charges
                g = jnp.where(ic > 0, g, 0.0)
                pw2 = 1.0 - relax[6]
                P_new = (P**pw2 + pw2 * g) ** (1.0 / pw2)
            d_ext = jnp.zeros(())
            if on[0]:
                d_ext = d_ext + amp[0] * is_cyc
            if on[1]:
                d_ext = d_ext + amp[1] * ic * (n / 100.0) * is_cyc
            if on[2]:
                d_ext = d_ext + amp[2] * _arr_kj(t, 80.0) * hours
            if on[5]:
                d_ext = d_ext + amp[5] * _arr_kj(t, -50.0) * is_cyc
            dL = (s_new - s) + (P_new - P) + d_ext
            L_new = L + dL
            ic_new = ic_sum + ic * is_cyc
            lam_new = amp[4] * ic_new / 100.0 if on[4] else lam
            lvl = e[EV_LEVEL].astype(int)
            q = caps[lvl] - L_new
            if on[3]:
                q = q - amp[3] * (n / 100.0) * jnp.asarray(_E3_WEIGHT)[lvl] * is_cyc
            return (L_new, s_new, P_new, lam_new, ic_new), (L_new, dL, q, lam_new)

        init = (jnp.zeros(()), s0, jnp.asarray(P_INIT), jnp.zeros(()), jnp.zeros(()))
        _, (L, dL, q, lam) = jax.lax.scan(body, init, ev)
        return L, dL, q, lam

    L, dL, q, lam = jax.vmap(one_cell)(z, events)
    return {"L": L, "dL": dL, "q": q, "lam": lam}


def observables(sim, theta, diag: bool):
    """Predictions aligned with the data vectors: per cell, discharge capacities (96: the
    first cycle of each segment is excluded), inefficiencies (96: cycles 0-23 of each
    segment, with the loss of the next cycle), RPT capacities (5) and, if ``diag``,
    LLI / LAM_NE / LAM_PE at the RPTs (5 each)."""
    q = sim["q"][:, Q_IDX]
    eps = sim["dL"][:, NEXT_IDX] / sim["q"][:, INEFF_IDX]
    rpt_cap = theta[6] - sim["L"][:, RPT_IDX]
    out = [q, eps, rpt_cap]
    if diag:
        lli = theta[7] * (sim["L"][:, RPT_IDX] - sim["L"][:, RPT_IDX[:1]])
        after = jnp.asarray(np.arange(len(RPT_IDX)) > 0, dtype=float)
        out += [lli, sim["lam"][:, RPT_IDX] + theta[8] * after, theta[9] * after + 0.0 * lli]
    return out
