"""PyBaMM fleet for forecast-v1 (needs ``pybamm``; NumPy + PyBaMM only).

One chemistry (OKane2022, LG M50, 5 Ah) with every degradation mechanism PyBaMM offers for
it active at once: solvent-diffusion-limited SEI with porosity change, lithium plating with
dead-lithium formation, particle swelling and cracking with SEI on cracks, and stress-driven
loss of active material. Cells differ by log-normal multipliers on the mechanism rates
(manufacturing variability) and by their operating protocol.

A cell runs ``SEGMENTS`` segments of ``SEGMENT_CYCLES`` cycles. In each segment the ambient
temperature and the CC charge rate are constant (then CV to C/20; discharge at 0.5C to
2.5 V). A 30-minute rest at each new temperature precedes the segment; a reference test
(RPT at 25 C: CC-CV charge, C/20 discharge recorded, CC-CV recharge) runs before the first
segment and after every segment.

Protocol distributions:
* ``id``: every segment T ~ U(10, 40) C, charge rate ~ U(0.3, 1.0) C.
* ``ood``: as ``id`` except segment 3 at T ~ U(0, 6) or U(44, 50) C and segment 5 at charge
  rate ~ U(1.1, 1.4) C; the first segment (the observed early window) is always ``id``.
"""

from __future__ import annotations

import json
import time

import numpy as np

SEGMENTS = 5
SEGMENT_CYCLES = 50
N_CYCLES = SEGMENTS * SEGMENT_CYCLES
DISCHARGE_RATE = 0.5
NOMINAL_AH = 5.0
RPT_POINTS = 80
PERIOD = "10 minutes"
T_RANGE = (10.0, 40.0)
RATE_RANGE = (0.3, 1.0)
# per-cell log-normal multipliers on OKane2022 values: (log mean, log sd)
CELL_PRIOR = {
    "sei_diffusivity": (np.log(4.0), 0.35),
    "plating_rate": (np.log(0.3), 0.4),
    "dead_li_decay": (np.log(100.0), 0.3),
    "lam_rate": (np.log(2.0), 0.4),
    "cracking_rate": (np.log(1.5), 0.3),
}
SUMMARY = {
    "lli": "Loss of lithium inventory [%]",
    "lam_ne": "Loss of active material in negative electrode [%]",
    "lam_pe": "Loss of active material in positive electrode [%]",
    "sei_ah": "Loss of capacity to negative SEI [A.h]",
    "sei_cracks_ah": "Loss of capacity to negative SEI on cracks [A.h]",
    "plating_ah": "Loss of capacity to negative lithium plating [A.h]",
}


def sample_cell(seed: int, kind: str = "id") -> dict:
    rng = np.random.default_rng(seed)
    params = {k: float(np.exp(rng.normal(*v))) for k, v in CELL_PRIOR.items()}
    temps = rng.uniform(*T_RANGE, SEGMENTS)
    rates = rng.uniform(*RATE_RANGE, SEGMENTS)
    if kind == "ood":
        temps[2] = rng.uniform(0.0, 6.0) if rng.random() < 0.5 else rng.uniform(44.0, 50.0)
        rates[4] = rng.uniform(1.1, 1.4)
    elif kind != "id":
        raise ValueError(kind)
    return {
        "seed": int(seed),
        "kind": kind,
        "params": params,
        "temperatures_c": [round(float(t), 2) for t in temps],
        "charge_rates": [round(float(r), 3) for r in rates],
    }


def _model_and_parameters(cell: dict):
    import pybamm

    options = {
        "SEI": "solvent-diffusion limited",
        "SEI porosity change": "true",
        "lithium plating": "partially reversible",
        "lithium plating porosity change": "true",
        "particle mechanics": ("swelling and cracking", "swelling only"),
        "SEI on cracks": "true",
        "loss of active material": "stress-driven",
    }
    model = pybamm.lithium_ion.DFN(options)
    p = pybamm.ParameterValues("OKane2022")
    m = cell["params"]
    p["SEI solvent diffusivity [m2.s-1]"] *= m["sei_diffusivity"]
    p["Lithium plating kinetic rate constant [m.s-1]"] *= m["plating_rate"]
    p["Dead lithium decay constant [s-1]"] *= m["dead_li_decay"]
    for side in ("Negative", "Positive"):
        p[f"{side} electrode LAM constant proportional term [s-1]"] *= m["lam_rate"]
        base = p[f"{side} electrode cracking rate"]
        p[f"{side} electrode cracking rate"] = lambda T_dim, _b=base, _f=m["cracking_rate"]: (
            _f * _b(T_dim)
        )
    p["Ambient temperature [K]"] = 298.15
    p["Initial temperature [K]"] = 298.15
    return model, p


def _rpt():
    import pybamm

    t, per = 298.15, PERIOD
    s = pybamm.step.string
    return (
        s("Rest for 1 hour", temperature=t, period=per),
        s("Charge at 0.3C until 4.2 V", temperature=t, period=per),
        s("Hold at 4.2 V until C/50", temperature=t, period=per),
        s("Rest for 1 hour", temperature=t, period=per),
        s("Discharge at 0.05C until 2.5 V", temperature=t, period=per),
        s("Rest for 1 hour", temperature=t, period=per),
        s("Charge at 0.3C until 4.2 V", temperature=t, period=per),
        s("Hold at 4.2 V until C/20", temperature=t, period=per),
    )


RPT_DISCHARGE_STEP = 4


def _cycle(temp_c, rate):
    import pybamm

    t, per = temp_c + 273.15, PERIOD
    s = pybamm.step.string
    return (
        s(f"Discharge at {DISCHARGE_RATE}C until 2.5 V", temperature=t, period=per),
        s(f"Charge at {rate}C until 4.2 V", temperature=t, period=per),
        s("Hold at 4.2 V until C/20", temperature=t, period=per),
    )


def _settle(temp_c):
    import pybamm

    return (pybamm.step.string("Rest for 30 minutes", temperature=temp_c + 273.15),)


def _cap(step):
    c = step["Discharge capacity [A.h]"].entries
    return float(c[-1] - c[0])


def simulate_cell(cell: dict) -> dict:
    import pybamm

    pybamm.set_logging_level("ERROR")
    model, p = _model_and_parameters(cell)
    steps, kinds = [_rpt()], ["rpt"]
    for seg in range(SEGMENTS):
        temp, rate = cell["temperatures_c"][seg], cell["charge_rates"][seg]
        steps.append(_settle(temp))
        kinds.append("settle")
        for _ in range(SEGMENT_CYCLES):
            steps.append(_cycle(temp, rate))
            kinds.append("cycle")
        steps.append(_rpt())
        kinds.append("rpt")
    t0 = time.time()
    sol = pybamm.Simulation(model, parameter_values=p, experiment=pybamm.Experiment(steps)).solve(
        calc_esoh=False
    )
    seconds = time.time() - t0
    expected = {"cycle": 3, "rpt": len(_rpt()), "settle": 1}
    qd, qc, rpt_q, rpt_v, rpt_grid, rpt_idx = [], [], [], [], [], []
    complete = True
    for i, kind in enumerate(kinds):
        cyc = sol.cycles[i] if i < len(sol.cycles) else None
        if cyc is None or len(cyc.steps) < expected[kind]:
            complete = False
            break
        if kind == "cycle":
            qd.append(_cap(cyc.steps[0]))
            qc.append(-(_cap(cyc.steps[1]) + _cap(cyc.steps[2])))
        elif kind == "rpt":
            dis = cyc.steps[RPT_DISCHARGE_STEP]
            cap = dis["Discharge capacity [A.h]"].entries
            cap = cap - cap[0]
            grid = np.linspace(0.0, cap[-1], RPT_POINTS)
            rpt_q.append(float(cap[-1]))
            rpt_grid.append(grid)
            rpt_v.append(np.interp(grid, cap, dis["Voltage [V]"].entries))
            rpt_idx.append(i)
    n = len(qd)
    temps = np.repeat(cell["temperatures_c"], SEGMENT_CYCLES)[:n]
    rates = np.repeat(cell["charge_rates"], SEGMENT_CYCLES)[:n]
    out = {
        "cell": json.dumps(cell),
        "seconds": seconds,
        "complete": complete and n == N_CYCLES,
        "qd": np.array(qd),
        "qc": np.array(qc),
        "temperature_c": temps,
        "charge_rate": rates,
        "rpt_capacity": np.array(rpt_q),
        "rpt_q_grid": np.array(rpt_grid),
        "rpt_voltage": np.array(rpt_v),
    }
    sv = sol.summary_variables
    for key, name in SUMMARY.items():
        try:
            vals = np.asarray(sv[name])
            out[f"rpt_{key}"] = vals[[j for j in rpt_idx if j < vals.size]]
        except KeyError:
            out[f"rpt_{key}"] = np.zeros(len(rpt_idx))
    return out
