"""Physical mode: translate a graph into :class:`birn.CompartmentNetwork` and audit the run."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from birn.lab.errors import LabError
from birn.lab.spec import Spec
from birn.reactors import (
    CompartmentNetwork,
    NetworkParameters,
    conservation_residual,
    simulate,
    species_balance_residual,
)
from birn.solvers import SolverConfig
from birn.stoichiometry import ReactionNetwork, conservation_laws

__all__ = ["default_solver", "prepare_times", "run_physical", "to_network"]

NEGATIVE_LIMIT = -1e-10


def default_solver() -> SolverConfig:
    """Adaptive ``tsit5`` with tolerances that the current JAX precision can reach."""
    if jax.config.read("jax_enable_x64"):
        return SolverConfig(method="tsit5", rtol=1e-8, atol=1e-10)
    return SolverConfig(method="tsit5", rtol=1e-5, atol=1e-7)


def to_network(spec: Spec) -> tuple[CompartmentNetwork, NetworkParameters, jax.Array]:
    """``(network, parameters, initial concentrations)`` for :func:`birn.simulate`.

    Compartment ``i`` is the ``i``-th node name in sorted order.
    """
    if spec.mode != "physical":
        raise LabError("to_network needs a graph with mode 'physical'")
    r = spec.resolved()
    names = sorted(r["nodes"])
    index = {name: i for i, name in enumerate(names)}
    nodes = [r["nodes"][name] for name in names]
    reactions = ReactionNetwork.from_dicts(
        r["species"],
        [(reaction["reactants"], reaction["products"]) for reaction in r["reactions"]],
        [reaction["id"] for reaction in r["reactions"]],
    )
    edges = {kind: [e for e in r["edges"] if e["kind"] == kind] for kind in ("passive", "directed")}
    pairs = {k: [(index[e["from"]], index[e["to"]]) for e in v] for k, v in edges.items()}
    conductance = {
        k: jnp.array([e["conductance"] for e in v]) if v else None for k, v in edges.items()
    }
    fed = any("feed" in node for node in nodes)
    still = {"flow_rate": 0.0, "concentration": [0.0] * len(r["species"])}
    feeds = [node.get("feed", still) for node in nodes]
    network = CompartmentNetwork(
        reactions,
        n_compartments=len(nodes),
        volumes=[node["volume"] for node in nodes],
        passive_edges=pairs["passive"] or None,
        directed_edges=pairs["directed"] or None,
        throughflow=fed,
    )
    params = NetworkParameters(
        rate_constants=jnp.array([node["k"] for node in nodes], dtype=float),
        passive_conductance=conductance["passive"],
        directed_conductance=conductance["directed"],
        flow_rate=jnp.array([feed["flow_rate"] for feed in feeds]) if fed else None,
        feed_concentration=jnp.array([f["concentration"] for f in feeds]) if fed else None,
    )
    return network, params, jnp.array([node["initial_c"] for node in nodes])


def prepare_times(ts: Any) -> np.ndarray:
    if ts is None:
        raise LabError("physical graphs need ts: the times at which to save the state")
    times = np.asarray(ts, dtype=float)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)):
        raise LabError("ts must be a list of at least two finite times")
    if np.any(np.diff(times) <= 0):
        raise LabError("ts must be strictly increasing")
    return times


def run_physical(spec: Spec, ts: np.ndarray, solver: SolverConfig) -> dict[str, Any]:
    """Integrate and audit. A failed solve is returned as such, never repaired."""
    network, params, initial = to_network(spec)
    trajectory = simulate(
        network, params, initial, ts, solver=replace(solver, throw=False), track_exchange=True
    )
    amounts = np.asarray(trajectory.amounts)
    concentrations = np.asarray(trajectory.concentrations)
    success = bool(trajectory.success) and bool(np.all(np.isfinite(amounts)))
    order = spec.ordering()
    column = {
        f"{node}.{species}": (i, s)
        for i, node in enumerate(order["nodes"])
        for s, species in enumerate(order["species"])
    }
    outputs = {}
    for name, references in spec.resolved()["outputs"].items():
        outputs[name] = np.stack([concentrations[:, *column[ref]] for ref in references], axis=1)

    diagnostics: dict[str, Any] = {
        "solver_steps": int(trajectory.num_steps),
        "min_concentration": float(concentrations.min()) if success else None,
        "balance_residual": None,
        "invariant_drift": None,
        "inventory": None,
    }
    warnings = []
    if success:
        diagnostics["balance_residual"] = float(species_balance_residual(trajectory, network))
        laws = conservation_laws(network.reactions.stoichiometric_matrix)
        if not network.throughflow and len(laws):
            diagnostics["invariant_drift"] = float(conservation_residual(trajectory, laws))
        diagnostics["inventory"] = {
            node: {
                species: {"start": float(amounts[0, i, s]), "end": float(amounts[-1, i, s])}
                for s, species in enumerate(order["species"])
            }
            for i, node in enumerate(order["nodes"])
        }
        if diagnostics["min_concentration"] < NEGATIVE_LIMIT:
            warnings.append(
                f"negative concentration {diagnostics['min_concentration']:.1e} mol/L; "
                "tighten the solver tolerances"
            )
    return {
        "success": success,
        "outputs": outputs,
        "states": {"amounts": amounts, "concentrations": concentrations},
        "diagnostics": diagnostics,
        "warnings": warnings,
    }
