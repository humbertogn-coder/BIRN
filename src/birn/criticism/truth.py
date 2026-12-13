"""Ground truth for criticism-v1: PyBaMM DFN ageing simulations (needs ``pybamm``).

Self-contained (NumPy + PyBaMM only) so that it runs in a separate environment from the JAX
code. Parameter set OKane2022 (LG M50, 5 Ah) with PyBaMM's degradation submodels.

World types (``WORLD_TYPES``):

* ``sei``: SEI growth (solvent-diffusion limited, with porosity change).
* ``plating``: SEI + lithium plating whose plated lithium turns into dead lithium within
  hours (PyBaMM "partially reversible" plating with the dead-lithium decay constant ~100x
  OKane2022 and the plating rate constant ~0.2x), i.e. effectively irreversible.
* ``cracking``: SEI + particle cracking, SEI growth on crack surfaces and stress-driven loss
  of active material - **outside** the textbook family.
* ``cracking_plating``: ``plating`` + the cracking mechanisms - **outside** the family.

(Development notes: PyBaMM's "irreversible" plating option with the OKane2022 rate constant
lost ~5 % of the capacity in the first charge; with slow dead-lithium formation the plated
lithium stripped back almost entirely and the world was indistinguishable from ``sei``.)

A cell runs 4 segments of 25 cycles; each segment has a temperature and a charge rate
(``LEVELS``); cycles are 0.5C discharge to 2.5 V, CC charge to 4.2 V, CV to C/20. A reference
performance test (RPT: C/20 discharge at 25 C, then C/3 CC-CV charge) is run before the
first segment and after each segment.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

WORLD_TYPES = {
    "sei": {"plating": False, "cracking": False},
    "plating": {"plating": True, "cracking": False},
    "cracking": {"plating": False, "cracking": True},
    "cracking_plating": {"plating": True, "cracking": True},
}
IN_FAMILY = ("sei", "plating")
TEMPERATURES_C = (10.0, 25.0, 40.0)
CHARGE_RATES = (0.3, 0.65, 1.0)
LEVELS = tuple(itertools.product(TEMPERATURES_C, CHARGE_RATES))
SEGMENTS = 4
SEGMENT_CYCLES = 25
DISCHARGE_RATE = 0.5
RPT_POINTS = 80  # points kept from each C/20 discharge curve
PERIOD = "10 minutes"  # output period of cycling and RPT steps (memory)
CELL_SD = 0.1
MAX_CELLS = 8
TARGETS = ((5.0, 0.65), (45.0, 0.3))  # held-out constant conditions (T C, charge C-rate)
TARGET_CYCLES = 150

# World prior: multipliers on OKane2022 values (log-normal sd) and the SEI activation energy.
WORLD_PRIOR = {
    "sei_diffusivity": (np.log(3.0), 0.5),  # log-normal multiplier on SEI solvent diffusivity
    "sei_ea_kj": (25.0, 55.0),  # uniform, kJ/mol (OKane2022: 38)
    "plating_rate": (np.log(0.2), 0.5),  # log-normal multiplier, plating rate constant
    "dead_li_decay": (np.log(100.0), 0.3),  # log-normal multiplier, dead-lithium decay
    "lam_rate": (0.0, np.log(5.0)),  # log-uniform multiplier 1-5 on LAM proportional terms
    "cracking_rate": (0.0, np.log(3.0)),  # log-uniform multiplier 1-3 on cracking rates
}


def sample_world(kind: str, seed: int) -> dict:
    if kind not in WORLD_TYPES:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    p = WORLD_PRIOR
    world = {
        "kind": kind,
        "seed": int(seed),
        "in_family": kind in IN_FAMILY,
        "sei_diffusivity": float(np.exp(rng.normal(*p["sei_diffusivity"]))),
        "sei_ea_kj": float(rng.uniform(*p["sei_ea_kj"])),
        "plating_rate": float(np.exp(rng.normal(*p["plating_rate"]))),
        "dead_li_decay": float(np.exp(rng.normal(*p["dead_li_decay"]))),
        "lam_rate": float(np.exp(rng.uniform(*p["lam_rate"]))),
        "cracking_rate": float(np.exp(rng.uniform(*p["cracking_rate"]))),
    }
    return world


def cell_multipliers(world_seed: int, n_cells: int) -> np.ndarray:
    """Per-cell multipliers on (SEI diffusivity, plating rate, LAM and cracking rates)."""
    if n_cells > MAX_CELLS:
        raise ValueError(f"at most {MAX_CELLS} cells")
    rng = np.random.default_rng(20_000 + world_seed)
    return np.exp(rng.normal(0.0, CELL_SD, (MAX_CELLS, 3)))[:n_cells]


def _model_and_parameters(world: dict, mult):
    import pybamm

    spec = WORLD_TYPES[world["kind"]]
    options = {"SEI": "solvent-diffusion limited", "SEI porosity change": "true"}
    if spec["plating"]:
        options["lithium plating"] = "partially reversible"
        options["lithium plating porosity change"] = "true"
    if spec["cracking"]:
        options["particle mechanics"] = ("swelling and cracking", "swelling only")
        options["SEI on cracks"] = "true"
        options["loss of active material"] = "stress-driven"
    model = pybamm.lithium_ion.DFN(options)
    param = pybamm.ParameterValues("OKane2022")
    m = np.ones(3) if mult is None else np.asarray(mult, dtype=float)
    param["SEI solvent diffusivity [m2.s-1]"] *= world["sei_diffusivity"] * m[0]
    param["SEI growth activation energy [J.mol-1]"] = world["sei_ea_kj"] * 1e3
    param["Lithium plating kinetic rate constant [m.s-1]"] *= world["plating_rate"] * m[1]
    param["Dead lithium decay constant [s-1]"] *= world["dead_li_decay"]
    for side in ("Negative", "Positive"):
        param[f"{side} electrode LAM constant proportional term [s-1]"] *= world["lam_rate"] * m[2]
        base = param[f"{side} electrode cracking rate"]
        factor = world["cracking_rate"] * m[2]
        param[f"{side} electrode cracking rate"] = lambda T_dim, _b=base, _f=factor: _f * _b(T_dim)
    return model, param


def _cycle_steps(temp_c: float, c_rate: float):
    import pybamm

    t = temp_c + 273.15
    per = PERIOD
    return (
        pybamm.step.string(
            f"Discharge at {DISCHARGE_RATE}C until 2.5 V", temperature=t, period=per
        ),
        pybamm.step.string(f"Charge at {c_rate}C until 4.2 V", temperature=t, period=per),
        pybamm.step.string("Hold at 4.2 V until C/20", temperature=t, period=per),
    )


def _rpt_steps():
    """Reference test at 25 C: CC-CV charge, rest, C/20 discharge (recorded), rest, CC-CV."""
    import pybamm

    t, per = 298.15, PERIOD
    return (
        pybamm.step.string("Rest for 1 hour", temperature=t, period=per),
        pybamm.step.string("Charge at 0.3C until 4.2 V", temperature=t, period=per),
        pybamm.step.string("Hold at 4.2 V until C/50", temperature=t, period=per),
        pybamm.step.string("Rest for 1 hour", temperature=t, period=per),
        pybamm.step.string("Discharge at 0.05C until 2.5 V", temperature=t, period=per),
        pybamm.step.string("Rest for 1 hour", temperature=t, period=per),
        pybamm.step.string("Charge at 0.3C until 4.2 V", temperature=t, period=per),
        pybamm.step.string("Hold at 4.2 V until C/20", temperature=t, period=per),
    )


RPT_DISCHARGE_STEP = 4


def _settle_steps(temp_c: float):
    """30 min rest at the new segment temperature (lets the solver re-initialise)."""
    import pybamm

    return (pybamm.step.string("Rest for 30 minutes", temperature=temp_c + 273.15),)


_SUMMARY = {
    "lli": "Loss of lithium inventory [%]",
    "lam_ne": "Loss of active material in negative electrode [%]",
    "lam_pe": "Loss of active material in positive electrode [%]",
    "sei_ah": "Loss of capacity to negative SEI [A.h]",
    "sei_cracks_ah": "Loss of capacity to negative SEI on cracks [A.h]",
    "plating_ah": "Loss of capacity to negative lithium plating [A.h]",
}


def _run(world, mult, cycles, with_rpt: bool):
    """``cycles``: list of (T C, charge C-rate) per cycle."""
    import pybamm

    pybamm.set_logging_level("ERROR")
    model, param = _model_and_parameters(world, mult)
    param["Ambient temperature [K]"] = 298.15
    param["Initial temperature [K]"] = 298.15
    steps, kinds = [], []
    if with_rpt:
        steps.append(_rpt_steps())
        kinds.append("rpt")
    for i, (temp, rate) in enumerate(cycles):
        if i % SEGMENT_CYCLES == 0:
            steps.append(_settle_steps(temp))
            kinds.append("settle")
        steps.append(_cycle_steps(temp, rate))
        kinds.append("cycle")
        if with_rpt and (i + 1) % SEGMENT_CYCLES == 0:
            steps.append(_rpt_steps())
            kinds.append("rpt")
    t0 = time.time()
    sim = pybamm.Simulation(model, parameter_values=param, experiment=pybamm.Experiment(steps))
    sol = sim.solve(calc_esoh=False)
    seconds = time.time() - t0
    return sol, kinds, seconds


def _step_capacity(step):
    cap = step["Discharge capacity [A.h]"].entries
    return float(cap[-1] - cap[0])


def simulate_cell(world: dict, levels, mult=None) -> dict:
    """Simulate one cell under a protocol (``levels``: SEGMENTS indices into ``LEVELS``)."""
    cycles = [LEVELS[k] for k in levels for _ in range(SEGMENT_CYCLES)]
    sol, kinds, seconds = _run(world, mult, cycles, with_rpt=True)
    out = {"seconds": seconds, "complete": len(sol.cycles) == len(kinds)}
    qd, qc, rpt_q, rpt_v, rpt_cap, rpt_idx = [], [], [], [], [], []
    expected = {"cycle": 3, "rpt": len(_rpt_steps()), "settle": 1}
    for i, (cyc, kind) in enumerate(zip(sol.cycles, kinds, strict=False)):
        if cyc is None or len(cyc.steps) < expected[kind]:
            out["complete"] = False
            break
        if kind == "cycle":
            qd.append(_step_capacity(cyc.steps[0]))
            qc.append(-(_step_capacity(cyc.steps[1]) + _step_capacity(cyc.steps[2])))
        elif kind == "rpt":
            dis = cyc.steps[RPT_DISCHARGE_STEP]
            cap = dis["Discharge capacity [A.h]"].entries
            cap = cap - cap[0]
            volt = dis["Voltage [V]"].entries
            grid = np.linspace(0.0, cap[-1], RPT_POINTS)
            rpt_q.append(float(cap[-1]))
            rpt_cap.append(grid)
            rpt_v.append(np.interp(grid, cap, volt))
            rpt_idx.append(i)
    n = len(qd)
    cond = np.array(cycles[:n])
    out.update(
        {
            "qd": np.array(qd),
            "qc": np.array(qc),
            "temperature_c": cond[:, 0],
            "charge_rate": cond[:, 1],
            "rpt_capacity": np.array(rpt_q),
            "rpt_q_grid": np.array(rpt_cap),
            "rpt_voltage": np.array(rpt_v),
        }
    )
    sv = sol.summary_variables
    for key, name in _SUMMARY.items():
        try:
            vals = np.asarray(sv[name])
            out[f"rpt_{key}"] = vals[[j for j in rpt_idx if j < vals.size]]
        except KeyError:
            out[f"rpt_{key}"] = np.zeros(len(rpt_idx))
    return out


def simulate_target(world: dict, temp_c: float, c_rate: float, n_cycles: int = TARGET_CYCLES):
    """Typical cell (multipliers 1) at constant conditions: per-cycle discharge capacity."""
    sol, _, seconds = _run(world, None, [(temp_c, c_rate)] * n_cycles, with_rpt=False)
    qd = [_step_capacity(c.steps[0]) for c in sol.cycles[1:] if c is not None and len(c.steps) == 3]
    return {"qd": np.array(qd), "seconds": seconds, "complete": len(qd) == n_cycles}


def ocp_tables(n: int = 2001) -> dict:
    """Electrode open-circuit potentials on a stoichiometry grid (for voltage-curve fits)."""
    import pybamm

    param = pybamm.ParameterValues("OKane2022")
    x = np.linspace(0.0, 1.0, n)
    out = {"sto": x}
    for side, key in (
        ("negative", "Negative electrode OCP [V]"),
        ("positive", "Positive electrode OCP [V]"),
    ):
        out[side] = np.asarray(param[key](pybamm.Vector(x)).evaluate()).ravel()
    return out
