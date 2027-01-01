"""Signal mode: compile a graph of causal units into one JAX function."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from birn.lab.errors import DomainError, LabError
from birn.lab.kinds import SIGNAL_KINDS
from birn.lab.spec import Spec, canonical_json
from birn.lab.validate import suggestion

__all__ = ["SignalProgram", "compile_signal", "prepare_inputs", "prepare_steps", "structure_key"]


class SignalProgram(NamedTuple):
    """``function(params, initial, inputs, dt) -> (outputs, states, lowest)``.

    ``params`` and ``initial`` are pytrees of arrays that can be changed or differentiated
    without recompiling. ``outputs`` and ``states`` map names to ``(T, width)`` arrays;
    ``lowest`` holds the smallest input seen by every unit that requires nonnegative input.
    """

    function: Callable[..., tuple[dict, dict, dict]]
    params: dict[str, dict[str, jax.Array]]
    initial: dict[str, jax.Array]


def structure_key(spec: Spec) -> str:
    """Everything that requires a new compilation: topology, integers and array shapes."""
    nodes = {}
    resolved = spec.resolved()
    for name, sources in spec.wiring().items():
        node = resolved["nodes"][name]
        rules = SIGNAL_KINDS[node["kind"]].params
        fixed = {k: v for k, v in node["params"].items() if rules[k].type == "int"}
        nodes[name] = {"kind": node["kind"], "fixed": fixed, "sources": sources}
    order = list(nodes)
    return canonical_json({"order": order, "nodes": nodes, "outputs": resolved["outputs"]})


@lru_cache(maxsize=64)
def _compile(key: str) -> Callable:
    structure = json.loads(key)

    def function(params, initial, inputs, dt):
        signals = {f"input.{name}": value for name, value in inputs.items()}
        states, lowest = {}, {}
        for name in structure["order"]:
            node = structure["nodes"][name]
            kind = SIGNAL_KINDS[node["kind"]]
            incoming = [signals[source] for source in node["sources"]]
            if kind.domain.startswith("nonnegative"):
                lowest[name] = jnp.min(incoming[0])
            output, state = kind.apply(
                {**node["fixed"], **params[name]}, initial.get(name), incoming, dt
            )
            signals[f"{name}.out"] = output
            if state.shape[1]:
                states[name] = state
        outputs = {
            name: jnp.concatenate([signals[reference] for reference in references], axis=1)
            for name, references in structure["outputs"].items()
        }
        return outputs, states, lowest

    return jax.jit(function)


def compile_signal(spec: Spec) -> SignalProgram:
    """Compile a signal graph. Specs that differ only in numbers share the compiled code."""
    if spec.mode != "signal":
        raise LabError("compile_signal needs a graph with mode 'signal'")
    params, initial = {}, {}
    for name, node in spec.resolved()["nodes"].items():
        rules = SIGNAL_KINDS[node["kind"]].params
        params[name] = {
            key: jnp.asarray(value, dtype=float)
            for key, value in node["params"].items()
            if rules[key].type != "int"
        }
        if "initial" in node:
            initial[name] = jnp.asarray(node["initial"], dtype=float)
    return SignalProgram(_compile(structure_key(spec)), params, initial)


def prepare_inputs(spec: Spec, inputs: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    """Check names, shapes and values. Every input becomes an array of shape ``(T, width)``."""
    declared = spec.resolved()["inputs"]
    if not isinstance(inputs, Mapping):
        raise LabError(f"inputs must map names to sequences; declared: {', '.join(declared)}")
    for name in inputs:
        if name not in declared:
            raise LabError(f"inputs.{name}: not declared. {suggestion(name, declared)}")
    arrays: dict[str, np.ndarray] = {}
    for name, entry in declared.items():
        if name not in inputs:
            raise LabError(f"inputs.{name}: missing; the graph declares this input")
        array = np.asarray(inputs[name], dtype=float)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or array.shape[1] != entry["width"] or not array.shape[0]:
            width = entry["width"]
            accepted = f"(T, {width})" + (" or (T,)" if width == 1 else "") + " with T >= 1"
            raise LabError(f"inputs.{name}: shape {np.shape(inputs[name])}; expected {accepted}")
        if not np.all(np.isfinite(array)):
            raise LabError(f"inputs.{name}: contains NaN or infinite values")
        arrays[name] = array
    lengths = {name: array.shape[0] for name, array in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise LabError(f"inputs must have the same number of samples, got {lengths}")
    return arrays


def prepare_steps(dt: Any, n_steps: int) -> np.ndarray:
    """A positive scalar, or one positive length per interval."""
    if dt is None:
        raise LabError("signal graphs need dt: a positive number or one value per interval")
    steps = np.asarray(dt, dtype=float)
    if steps.shape not in ((), (n_steps,)):
        raise LabError(f"dt has shape {steps.shape}; expected a scalar or ({n_steps},)")
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        raise LabError("dt must be finite and positive")
    return steps


def run_signal(
    spec: Spec, inputs: dict[str, np.ndarray], dt: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate prepared arrays and check the domain of every unit."""
    program = compile_signal(spec)
    arrays = {name: jnp.asarray(value, dtype=float) for name, value in inputs.items()}
    outputs, states, lowest = program.function(
        program.params, program.initial, arrays, jnp.asarray(dt, dtype=float)
    )
    for name, value in lowest.items():
        if float(value) < 0.0:
            kind = spec.resolved()["nodes"][name]["kind"]
            raise DomainError(
                f"nodes.{name} ({kind}) received {float(value):g}; it accepts nonnegative input "
                "only. Shift or split the signal first (birn.encoding.split_signed)."
            )
    to_numpy = {name: np.asarray(value) for name, value in outputs.items()}
    return to_numpy, {name: np.asarray(value) for name, value in states.items()}
