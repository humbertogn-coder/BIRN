"""Validation of an architecture mapping (schema version 1).

:func:`check` is the only validator. It returns the *resolved* mapping (numbers normalized,
defaults filled in) together with every problem found, so that JSON files, Python
dictionaries and edited specs all pass through the same rules before JAX is involved.
"""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from birn.lab.errors import Issue
from birn.lab.kinds import PHYSICAL_KINDS, SIGNAL_KINDS, Param
from birn.stoichiometry import ReactionNetwork

__all__ = ["SCHEMA_VERSION", "check", "parse_path", "plain"]

SCHEMA_VERSION = 1
PHYSICAL_UNITS = {"time": "s", "volume": "L", "amount": "mol"}
TIME_LABELS = ("dimensionless", "sample", "s", "min", "h")
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_STEP = re.compile(r"([A-Za-z][A-Za-z0-9_]*)((?:\[\d+\])*)\Z")


def plain(value: Any, path: str = "spec") -> Any:
    """Copy ``value`` into JSON types. NumPy scalars and arrays are converted."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"{path}: keys must be strings, got {key!r}")
        return {key: plain(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, f"{path}[{i}]") for i, item in enumerate(value)]
    raise TypeError(f"{path}: {type(value).__name__} is not JSON-compatible")


def parse_path(path: str) -> list[str | int] | None:
    """``"nodes.right.k[0]"`` -> ``["nodes", "right", "k", 0]``; ``None`` if malformed."""
    keys: list[str | int] = []
    for step in path.split("."):
        match = _STEP.match(step)
        if match is None:
            return None
        keys.append(match.group(1))
        keys.extend(int(index) for index in re.findall(r"\d+", match.group(2)))
    return keys


def _member(name: Any, names) -> bool:
    return isinstance(name, str) and name in names


def suggestion(name: Any, options) -> str:
    """``Did you mean ...?`` or the list of accepted names."""
    options = [str(option) for option in options]
    close = difflib.get_close_matches(str(name), options, n=3, cutoff=0.6)
    if close:
        return "Did you mean " + " or ".join(f"'{option}'" for option in close) + "?"
    return f"Available: {', '.join(options)}." if options else "None is defined."


class _Checker:
    """Collects issues. Every method returns a normalized value, or ``None`` after an issue."""

    def __init__(self) -> None:
        self.issues: list[Issue] = []

    def fail(self, path: str, value: Any, expected: str, fix: str = "") -> None:
        self.issues.append(Issue(path, value, expected, fix))

    def number(self, path: str, value: Any, rule: Param) -> float | int | None:
        good = isinstance(value, (int, float)) and not isinstance(value, bool)
        good = good and math.isfinite(value)
        if good and rule.type == "int":
            good = float(value).is_integer()
        if good and rule.minimum is not None:
            good = value > rule.minimum if rule.exclusive else value >= rule.minimum
        if not good:
            self.fail(path, value, rule.expected)
            return None
        return int(value) if rule.type == "int" else float(value) + 0.0  # + 0.0 removes -0.0

    def vector(
        self, path: str, value: Any, length: int | None, rule: Param, meaning: str = ""
    ) -> list[float] | None:
        meaning = f" ({meaning})" if meaning else ""
        if not isinstance(value, list) or (length is not None and len(value) != length):
            size = "" if length is None else f" of length {length}"
            self.fail(path, value, f"a list{size}{meaning}")
            return None
        entries = [self.number(f"{path}[{i}]", item, rule) for i, item in enumerate(value)]
        return None if any(entry is None for entry in entries) else entries

    def mapping(
        self, path: str, value: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()
    ) -> dict[str, Any] | None:
        """Check the field names of ``value``. Returns it when it is a mapping."""
        if not isinstance(value, dict):
            self.fail(path or "spec", value, "a mapping")
            return None
        prefix = f"{path}." if path else ""
        allowed = (*required, *optional)
        for name in value:
            if name not in allowed:
                fix = suggestion(name, allowed)
                self.fail(f"{prefix}{name}", value[name], "no such field here", fix)
        for name in required:
            if name not in value:
                self.fail(f"{prefix}{name}", None, "a value: this field is required")
        return value

    def named(self, path: str, value: Any, noun: str) -> dict[str, Any]:
        """Check a mapping whose keys are user-chosen identifiers."""
        if not isinstance(value, dict):
            self.fail(path, value, f"a mapping from {noun} names to their definition")
            return {}
        for name in value:
            self.identifier(f"{path}.{name}", name)
        return value

    def identifier(self, path: str, name: Any) -> bool:
        if not isinstance(name, str) or not _IDENTIFIER.match(name) or name == "input":
            expected = "a name made of letters, digits and underscores, starting with a letter"
            self.fail(path, name, expected, "The name 'input' is reserved.")
            return False
        return True


def check(mapping: Any) -> tuple[dict[str, Any], list[Issue]]:
    """Return ``(resolved, issues)``. ``resolved`` is meaningful only if ``issues`` is empty."""
    checker = _Checker()
    if not isinstance(mapping, dict):
        checker.fail("spec", mapping, "a mapping")
        return {}, checker.issues
    version = mapping.get("schema_version")
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        checker.fail("schema_version", version, f"{SCHEMA_VERSION}, the only supported version")
        return {}, checker.issues
    mode = mapping.get("mode")
    if mode not in ("signal", "physical"):
        fix = "A signal block stores a feature; a physical compartment stores material."
        checker.fail("mode", mode, "'signal' or 'physical'", fix)
        return {}, checker.issues
    resolved = _signal(checker, mapping) if mode == "signal" else _physical(checker, mapping)
    if not checker.issues:
        resolved["trainable"] = _trainable(checker, mapping.get("trainable", []), resolved)
    return resolved, checker.issues


# ------------------------------------------------------------------------------ signal mode
def _signal(checker: _Checker, mapping: dict[str, Any]) -> dict[str, Any]:
    required = ("schema_version", "mode", "inputs", "nodes", "edges", "outputs")
    checker.mapping("", mapping, required, ("units", "trainable"))

    units = mapping.get("units", {"time": "dimensionless"})
    if checker.mapping("units", units, ("time",)) and units.get("time") not in TIME_LABELS:
        checker.fail("units.time", units.get("time"), f"one of {', '.join(TIME_LABELS)}")

    inputs = {}
    for name, entry in checker.named("inputs", mapping.get("inputs", {}), "input").items():
        if checker.mapping(f"inputs.{name}", entry, ("width",)) and "width" in entry:
            rule = Param("int", minimum=1)
            inputs[name] = {"width": checker.number(f"inputs.{name}.width", entry["width"], rule)}
    if not inputs:
        checker.fail("inputs", mapping.get("inputs"), "at least one input sequence")

    nodes: dict[str, Any] = {}
    given_initial: dict[str, Any] = {}
    for name, entry in checker.named("nodes", mapping.get("nodes", {}), "node").items():
        path = f"nodes.{name}"
        if checker.mapping(path, entry, ("kind",), ("params", "initial")) is None:
            continue
        if not _member(entry.get("kind"), SIGNAL_KINDS):
            fix = suggestion(entry.get("kind"), SIGNAL_KINDS)
            if _member(entry.get("kind"), PHYSICAL_KINDS):
                fix = "Compartments belong to graphs with mode 'physical'."
            checker.fail(f"{path}.kind", entry.get("kind"), "a registered signal kind", fix)
            continue
        kind = SIGNAL_KINDS[entry["kind"]]
        params = entry.get("params", {})
        checked = {}
        if checker.mapping(f"{path}.params", params, tuple(kind.params)) is not None:
            for key, rule in kind.params.items():
                if key not in params:
                    continue
                where = f"{path}.params.{key}"
                if rule.type == "vector":
                    checked[key] = checker.vector(where, params[key], None, rule)
                else:
                    checked[key] = checker.number(where, params[key], rule)
        nodes[name] = {"kind": kind.name, "params": checked}
        if "initial" in entry:
            given_initial[name] = entry["initial"]

    sources = {f"input.{name}" for name in inputs} | {f"{name}.out" for name in nodes}
    wiring: dict[str, dict[str, str]] = {name: {} for name in nodes}
    edges = []
    entries = mapping.get("edges", [])
    if not isinstance(entries, list):
        checker.fail("edges", entries, "a list of edges")
        entries = []
    for i, edge in enumerate(entries):
        path = f"edges[{i}]"
        if checker.mapping(path, edge, ("from", "to")) is None:
            continue
        source, target = edge.get("from"), edge.get("to")
        if not _member(source, sources):
            fix = suggestion(source, sorted(sources))
            checker.fail(f"{path}.from", source, "an input or the output of a node", fix)
            continue
        node, _, port = target.partition(".") if isinstance(target, str) else ("", "", "")
        if node not in nodes:
            expected = "the input port of an existing node, such as 'node.in'"
            checker.fail(f"{path}.to", target, expected, suggestion(node, sorted(nodes)))
            continue
        ports = SIGNAL_KINDS[nodes[node]["kind"]].ports
        if not (port in ports if ports else re.fullmatch(r"in[1-9]\d*", port)):
            expected = f"a port of '{node}': {', '.join(ports) if ports else 'in1, in2, ...'}"
            checker.fail(f"{path}.to", target, expected)
            continue
        if port in wiring[node]:
            fix = "Combine several sources with a 'concat' or 'mix' node."
            checker.fail(f"{path}.to", target, "one source per input port", fix)
            continue
        wiring[node][port] = source
        edges.append({"from": source, "to": target})

    for name, ports in wiring.items():
        kind = SIGNAL_KINDS[nodes[name]["kind"]]
        if kind.ports is None:
            expected_ports = [f"in{i + 1}" for i in range(max(len(ports), 1))]
        else:
            expected_ports = list(kind.ports)
        missing = [port for port in expected_ports if port not in ports]
        if missing:
            expected = f"a source for every port; '{missing[0]}' is not connected"
            checker.fail(f"nodes.{name}", sorted(ports), expected)
        weights = nodes[name]["params"].get("weights")
        if weights is not None and not missing and len(weights) != len(ports):
            expected = f"one weight for each of the {len(ports)} connected ports"
            checker.fail(f"nodes.{name}.params.weights", weights, expected)

    outputs = _outputs(checker, mapping.get("outputs"), sources, "such as 'node.out'")
    resolved = {
        "schema_version": SCHEMA_VERSION,
        "mode": "signal",
        "units": units,
        "inputs": inputs,
        "nodes": nodes,
        "edges": edges,
        "outputs": outputs,
    }
    if checker.issues:
        return resolved

    order, cycle = topological_order(wiring)
    if cycle:
        fix = (
            "Signal feedback is not supported in this release. Physical exchange between "
            "compartments may form cycles."
        )
        checker.fail("edges", " -> ".join(cycle), "a graph without loops", fix)
        return resolved
    _widths_and_states(checker, resolved, wiring, order, given_initial)
    return resolved


def _widths_and_states(checker, resolved, wiring, order, given_initial) -> None:
    widths = {f"input.{name}": entry["width"] for name, entry in resolved["inputs"].items()}
    for name in order:
        node = resolved["nodes"][name]
        kind = SIGNAL_KINDS[node["kind"]]
        incoming = [widths[wiring[name][port]] for port in sorted(wiring[name], key=port_index)]
        if kind.name == "mix" and len(set(incoming)) > 1:
            checker.fail(f"nodes.{name}", incoming, "sources of equal width")
        widths[f"{name}.out"] = kind.width(incoming)
        size = kind.state_size(node["params"], incoming[0])
        if kind.has_initial:
            rule = Param()
            initial = given_initial.get(name, [0.0] * size)
            where = f"nodes.{name}.initial"
            node["initial"] = checker.vector(where, initial, size, rule, "one number per state")
        elif name in given_initial:
            fix = "Set params.padding instead." if kind.name == "delay" else ""
            expected = f"no initial state: a '{kind.name}' unit does not take one"
            checker.fail(f"nodes.{name}.initial", given_initial[name], expected, fix)


def port_index(port: str) -> int:
    """``in`` -> 0, ``in3`` -> 3."""
    return int(port[2:] or 0)


def topological_order(wiring: dict[str, dict[str, str]]) -> tuple[list[str], list[str]]:
    """Order of evaluation (ties by name) and, if there is a loop, the nodes that form it."""
    parents = {
        name: {src.partition(".")[0] for src in ports.values() if not src.startswith("input.")}
        for name, ports in wiring.items()
    }
    order: list[str] = []
    waiting = dict(parents)
    while waiting:
        ready = sorted(name for name, needs in waiting.items() if not needs & waiting.keys())
        if not ready:
            break
        order.extend(ready)
        for name in ready:
            del waiting[name]
    if not waiting:
        return order, []
    # Every remaining node has a remaining parent: walking backwards must close a loop.
    trail = [min(waiting)]
    while True:
        parent = min(parents[trail[-1]] & waiting.keys())
        if parent in trail:
            loop = [*trail[trail.index(parent) :], parent]
            return order, loop[::-1]
        trail.append(parent)


def _outputs(checker: _Checker, value: Any, sources: set[str], example: str) -> dict[str, Any]:
    outputs = {}
    for name, references in checker.named("outputs", value, "output").items():
        path = f"outputs.{name}"
        if not isinstance(references, list) or not references:
            checker.fail(path, references, f"a non-empty list of references {example}")
            continue
        for i, reference in enumerate(references):
            if not _member(reference, sources):
                fix = suggestion(reference, sorted(sources))
                checker.fail(f"{path}[{i}]", reference, f"an existing signal {example}", fix)
            elif reference in references[:i]:
                checker.fail(f"{path}[{i}]", reference, "each signal once per output")
        outputs[name] = references
    if isinstance(value, dict) and not value:
        checker.fail("outputs", value, "at least one named output")
    return outputs


# ---------------------------------------------------------------------------- physical mode
_NONNEGATIVE = Param(minimum=0.0)


def _physical(checker: _Checker, mapping: dict[str, Any]) -> dict[str, Any]:
    required = ("schema_version", "mode", "units", "species", "reactions", "nodes", "outputs")
    checker.mapping("", mapping, required, ("edges", "trainable"))

    units = mapping.get("units")
    if units is not None and units != PHYSICAL_UNITS:
        fix = "Convert your values first. Concentrations are mol/L and conductances L/s."
        checker.fail("units", units, f"{PHYSICAL_UNITS}, the only supported set", fix)

    species = mapping.get("species")
    if not isinstance(species, list) or not species:
        checker.fail("species", species, "a non-empty list of species names")
        species = []
    for i, name in enumerate(species):
        if checker.identifier(f"species[{i}]", name) and name in species[:i]:
            checker.fail(f"species[{i}]", name, "unique species names")

    reactions = _reactions(checker, mapping.get("reactions"), species)
    nodes = {}
    for name, entry in checker.named("nodes", mapping.get("nodes", {}), "node").items():
        node = _compartment(checker, f"nodes.{name}", entry, len(species), len(reactions))
        if node is not None:
            nodes[name] = node
    if not nodes and not checker.issues:
        checker.fail("nodes", mapping.get("nodes"), "at least one compartment")

    edges = _transfers(checker, mapping.get("edges", []), nodes, len(species))
    sources = {f"{node}.{s}" for node in nodes for s in species if isinstance(s, str)}
    outputs = _outputs(checker, mapping.get("outputs"), sources, "such as 'node.species'")
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "physical",
        "units": units,
        "species": species,
        "reactions": reactions,
        "nodes": nodes,
        "edges": edges,
        "outputs": outputs,
    }


def _reactions(checker: _Checker, entries: Any, species: list[str]) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        checker.fail("reactions", entries, "a list of reactions (it may be empty)")
        return []
    reactions: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        path = f"reactions[{i}]"
        before = len(checker.issues)
        sides = {}
        if checker.mapping(path, entry, ("id", "reactants", "products")) is not None:
            if checker.identifier(f"{path}.id", entry.get("id")) and any(
                entry["id"] == other["id"] for other in reactions
            ):
                checker.fail(f"{path}.id", entry["id"], "a unique reaction id")
            for side in ("reactants", "products"):
                sides[side] = {}
                if not isinstance(entry.get(side), dict):
                    expected = "a mapping from species to stoichiometric coefficient"
                    checker.fail(f"{path}.{side}", entry.get(side), expected)
                    continue
                for name, value in entry[side].items():
                    where = f"{path}.{side}.{name}"
                    if name not in species:
                        fix = suggestion(name, species)
                        checker.fail(where, name, "a declared species", fix)
                    sides[side][name] = checker.number(where, value, Param("int", minimum=1))
            if len(checker.issues) == before:
                try:
                    pair = (sides["reactants"], sides["products"])
                    ReactionNetwork.from_dicts(species, [pair])
                except ValueError as error:
                    checker.fail(path, entry, f"a valid reaction: {error}")
        reactions.append({"id": entry.get("id") if isinstance(entry, dict) else None, **sides})
    return reactions


def _compartment(checker, path, entry, n_species, n_reactions) -> dict[str, Any] | None:
    if checker.mapping(path, entry, ("kind", "volume", "initial_c", "k"), ("feed",)) is None:
        return None
    if not _member(entry.get("kind"), PHYSICAL_KINDS):
        fix = suggestion(entry.get("kind"), PHYSICAL_KINDS)
        if _member(entry.get("kind"), SIGNAL_KINDS):
            fix = "Signal units belong to graphs with mode 'signal'."
        checker.fail(f"{path}.kind", entry.get("kind"), "a registered physical kind", fix)
        return {}
    kind = PHYSICAL_KINDS[entry["kind"]]
    node: dict[str, Any] = {"kind": kind.name}
    if "volume" in entry:
        rule = Param(minimum=0.0, exclusive=True)
        node["volume"] = checker.number(f"{path}.volume", entry["volume"], rule)
    for key, length, meaning in (
        ("initial_c", n_species, "one concentration per species"),
        ("k", n_reactions, "one rate constant per reaction"),
    ):
        if key in entry:
            where = f"{path}.{key}"
            node[key] = checker.vector(where, entry[key], length, _NONNEGATIVE, meaning)
    feed = entry.get("feed")
    if feed is None:
        if kind.feed == "required":
            checker.fail(f"{path}.feed", None, "flow_rate and concentration: a cstr has a feed")
    elif kind.feed == "forbidden":
        fix = "Use kind 'compartment' or 'cstr' for an open vessel."
        checker.fail(f"{path}.feed", feed, "no feed: a batch vessel has no external flow", fix)
    elif checker.mapping(f"{path}.feed", feed, ("flow_rate", "concentration")) is not None:
        node["feed"] = {}
        if "flow_rate" in feed:
            where = f"{path}.feed.flow_rate"
            node["feed"]["flow_rate"] = checker.number(where, feed["flow_rate"], _NONNEGATIVE)
        if "concentration" in feed:
            where = f"{path}.feed.concentration"
            node["feed"]["concentration"] = checker.vector(
                where, feed["concentration"], n_species, _NONNEGATIVE, "one value per species"
            )
    return node


def _transfers(checker, entries, nodes, n_species) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        checker.fail("edges", entries, "a list of edges")
        return []
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for i, edge in enumerate(entries):
        path = f"edges[{i}]"
        if checker.mapping(path, edge, ("kind", "from", "to", "conductance")) is None:
            continue
        kind, source, target = edge.get("kind"), edge.get("from"), edge.get("to")
        if kind not in ("passive", "directed"):
            checker.fail(f"{path}.kind", kind, "'passive' or 'directed'")
        known = True
        for key, name in (("from", source), ("to", target)):
            if not _member(name, nodes):
                known = False
                fix = suggestion(name, sorted(nodes))
                checker.fail(f"{path}.{key}", name, "an existing compartment", fix)
        if known and source == target:
            checker.fail(path, source, "two different compartments")
        elif known and isinstance(kind, str):
            pair = tuple(sorted((source, target))) if kind == "passive" else (source, target)
            if (kind, *pair) in seen:
                fix = "A passive edge works in both directions, so it is entered once."
                fix = fix if kind == "passive" else "Add the conductances instead."
                checker.fail(path, f"{source} -> {target}", f"one {kind} edge per pair", fix)
            seen.add((kind, *pair))
        conductance = None
        if "conductance" in edge:
            where = f"{path}.conductance"
            conductance = checker.vector(
                where, edge["conductance"], n_species, _NONNEGATIVE, "one value per species, L/s"
            )
        edges.append({"kind": kind, "from": source, "to": target, "conductance": conductance})
    return edges


# ------------------------------------------------------------------------------- trainable
def _trainable_rule(keys: list[str | int], resolved: dict[str, Any]) -> tuple[str, ...]:
    """Transforms accepted for the parameter at ``keys`` (empty: it cannot be trained)."""
    if resolved["mode"] == "signal":
        if len(keys) == 4 and keys[0] == "nodes" and keys[2] == "params":
            kind = SIGNAL_KINDS[resolved["nodes"][keys[1]]["kind"]]
            return kind.params[keys[3]].trainable
        return ()
    rate = len(keys) == 4 and keys[0] == "nodes" and keys[2] == "k"
    conductance = len(keys) == 4 and keys[0] == "edges" and keys[2] == "conductance"
    return ("softplus", "bounded") if rate or conductance else ()


def _trainable(checker: _Checker, entries: Any, resolved: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        checker.fail("trainable", entries, "a list of entries with a path and a transform")
        return []
    result: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        where = f"trainable[{i}]"
        if checker.mapping(where, entry, ("path", "transform"), ("bounds", "init")) is None:
            continue
        path, transform = entry.get("path"), entry.get("transform")
        keys = parse_path(path) if isinstance(path, str) else None
        value: Any = resolved
        try:
            for key in keys or [None]:
                value = value[key]
        except (KeyError, IndexError, TypeError):
            checker.fail(f"{where}.path", path, "the path of an existing parameter")
            continue
        transforms = _trainable_rule(keys, resolved)
        if not transforms:
            expected = "a rate, tau, kappa, weights, k[i] or conductance[i] parameter"
            fix = "Structure, integers, volumes and initial states are not trainable."
            checker.fail(f"{where}.path", path, expected, fix)
            continue
        if any(path == other["path"] for other in result):
            checker.fail(f"{where}.path", path, "each parameter once")
        if transform not in transforms:
            checker.fail(f"{where}.transform", transform, f"one of {', '.join(transforms)}")
            continue
        item = {"path": path, "transform": transform}
        low, high = 0.0, math.inf
        if transform == "bounded":
            bounds = checker.vector(f"{where}.bounds", entry.get("bounds"), 2, _NONNEGATIVE)
            if bounds is None:
                continue
            if bounds[0] >= bounds[1]:
                checker.fail(f"{where}.bounds", bounds, "[low, high] with low < high")
                continue
            (low, high), item["bounds"] = bounds, bounds
        elif "bounds" in entry:
            checker.fail(f"{where}.bounds", entry["bounds"], "no bounds for this transform")
        init = entry.get("init", value)
        if transform in ("softplus", "bounded"):
            init = checker.number(f"{where}.init", init, Param())
            if init is not None and not low < init < high:
                expected = f"a starting value strictly between {low:g} and {high:g}"
                fix = "A value of exactly zero is a structural zero and stays frozen."
                checker.fail(f"{where}.init", init, expected, fix)
        else:
            init = checker.vector(f"{where}.init", init, len(value), Param())
            if init is not None and transform == "softmax":
                if min(init) <= 0 or not math.isclose(sum(init), 1.0, abs_tol=1e-9):
                    checker.fail(f"{where}.init", init, "positive weights that add up to 1")
        item["init"] = init
        result.append(item)
    return result
