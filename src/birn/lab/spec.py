"""Immutable, validated description of a graph, and its JSON form."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

from birn.lab.errors import Issue, LabError, SpecError
from birn.lab.kinds import PHYSICAL_KINDS, SIGNAL_KINDS
from birn.lab.validate import check, parse_path, plain, port_index, suggestion, topological_order

__all__ = [
    "Spec",
    "ValidationReport",
    "canonical_json",
    "example",
    "example_mapping",
    "examples",
    "from_dict",
    "load",
    "validate",
]


def canonical_json(value: Any) -> str:
    """The one encoder used for hashing: sorted keys, no spaces, ordered lists preserved."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class ValidationReport:
    """Outcome of :func:`validate`: ``ok``, ``issues`` and a readable ``summary()``."""

    def __init__(self, issues: list[Issue]):
        self.issues = tuple(issues)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> str:
        return "valid architecture" if self.ok else str(SpecError(self.issues))

    def __repr__(self) -> str:
        return f"ValidationReport({self.summary()})"


class Spec:
    """A validated graph. Instances never change: every edit returns a new one.

    Build it with :func:`from_dict`, :func:`load` or :func:`example`. Two specs are equal when
    they describe the same graph, whatever the order of their dictionary keys.
    """

    __slots__ = ("_resolved", "_written", "hash")

    def __init__(self, mapping: Mapping[str, Any]):
        try:
            written = plain(mapping)
        except TypeError as error:
            raise SpecError([Issue("spec", type(mapping).__name__, str(error))]) from error
        resolved, issues = check(written)
        if issues:
            raise SpecError(issues)
        object.__setattr__(self, "_written", copy.deepcopy(written))
        object.__setattr__(self, "_resolved", copy.deepcopy(resolved))
        object.__setattr__(self, "hash", _digest(resolved))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a Spec is immutable; use spec.replace(path, value)")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Spec) and self.hash == other.hash

    def __hash__(self) -> int:
        return hash(self.hash)

    def __reduce__(self):
        return Spec, (self._written,)

    def __repr__(self) -> str:
        names = ", ".join(sorted(self._resolved["nodes"])) or "none"
        return f"<Spec {self.mode}, nodes: {names}, {self.hash[:10]}>"

    # -------------------------------------------------------------------------- content
    @property
    def mode(self) -> str:
        return self._resolved["mode"]

    def to_dict(self) -> dict[str, Any]:
        """An editable copy of the mapping as it was written. Pass it to :func:`from_dict`."""
        return copy.deepcopy(self._written)

    def resolved(self) -> dict[str, Any]:
        """A copy with numbers normalized and every default filled in."""
        return copy.deepcopy(self._resolved)

    def validate(self) -> ValidationReport:
        return ValidationReport(check(self.to_dict())[1])

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write JSON. An existing file is kept unless ``overwrite=True``."""
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._written, indent=2, allow_nan=False) + "\n"
        target.write_text(text, encoding="utf-8")
        return target

    def replace(self, path: str, value: Any) -> Spec:
        """Return a new spec with one existing field changed, e.g. ``"nodes.slow.params.rate"``.

        List entries use brackets, e.g. ``"nodes.right.k[0]"``. To add or remove nodes and
        edges, edit :meth:`to_dict` and call :func:`from_dict`.
        """
        keys = parse_path(path)
        if keys is None:
            raise SpecError([Issue(path, value, "a path such as 'nodes.slow.params.rate'")])
        edited, reference = self.to_dict(), self._resolved
        target: Any = edited
        for depth, key in enumerate(keys):
            options = target if isinstance(target, dict) else range(len(target))
            # Optional fields that were not written exist in the resolved mapping.
            defaulted = isinstance(reference, dict) and key in reference
            if key not in options and not (defaulted and isinstance(target, dict)):
                shown = list(options) if isinstance(target, dict) else [f"[{i}]" for i in options]
                fix = suggestion(key, shown)
                issue = Issue(path, key, f"an existing field (step {depth + 1})", fix)
                raise SpecError([issue])
            if depth == len(keys) - 1:
                target[key] = plain(value, path)
                break
            if key not in options:
                target[key] = copy.deepcopy(reference[key])
            target = target[key]
            try:
                reference = reference[key]
            except (KeyError, IndexError, TypeError):
                reference = None
            if not isinstance(target, (dict, list)):
                issue = Issue(path, target, f"a field inside '{key}', which is a single value")
                raise SpecError([issue])
        return Spec(edited)

    # ---------------------------------------------------------------------- index maps
    def ordering(self) -> dict[str, Any]:
        """Axis labels: nodes (sorted), species, reactions and the columns of every output."""
        r = self._resolved
        maps: dict[str, Any] = {
            "nodes": sorted(r["nodes"]),
            "outputs": {name: self.output_columns(name) for name in sorted(r["outputs"])},
        }
        if self.mode == "physical":
            maps["species"] = list(r["species"])
            maps["reactions"] = [reaction["id"] for reaction in r["reactions"]]
        else:
            maps["states"] = {
                name: self.state_size(name) for name in maps["nodes"] if self.state_size(name)
            }
        return maps

    def wiring(self) -> dict[str, list[str]]:
        """Signal mode: ordered sources of every node, in evaluation order."""
        ports: dict[str, dict[str, str]] = {name: {} for name in self._resolved["nodes"]}
        for edge in self._resolved["edges"]:
            node, _, port = edge["to"].partition(".")
            ports[node][port] = edge["from"]
        order, _ = topological_order(ports)
        return {
            name: [ports[name][p] for p in sorted(ports[name], key=port_index)] for name in order
        }

    def widths(self) -> dict[str, int]:
        """Signal mode: number of channels of every input and node output."""
        r = self._resolved
        widths = {f"input.{name}": entry["width"] for name, entry in r["inputs"].items()}
        for name, sources in self.wiring().items():
            kind = SIGNAL_KINDS[r["nodes"][name]["kind"]]
            widths[f"{name}.out"] = kind.width([widths[source] for source in sources])
        return widths

    def state_size(self, name: str | None = None) -> int:
        """Stored numbers of one node, or of the whole graph. Delay buffers are included."""
        r = self._resolved
        if name is None:
            return sum(self.state_size(node) for node in r["nodes"])
        if self.mode == "physical":
            return len(r["species"])
        node = r["nodes"][name]
        return SIGNAL_KINDS[node["kind"]].state_size(node["params"], self.widths()[f"{name}.out"])

    def output_columns(self, name: str) -> list[str]:
        """Column labels of one output. Wider signals are labelled ``node.out[channel]``."""
        references = self._resolved["outputs"][name]
        if self.mode == "physical":
            return list(references)
        widths, columns = self.widths(), []
        for reference in references:
            width = widths[reference]
            columns += [reference] if width == 1 else [f"{reference}[{i}]" for i in range(width)]
        return columns

    def notes(self) -> list[str]:
        """Warnings that follow from the structure alone."""
        r, notes = self._resolved, []
        if self.mode == "physical":
            return notes
        used = {source for sources in self.wiring().values() for source in sources}
        used |= {source for references in r["outputs"].values() for source in references}
        for source in sorted(self.widths().keys() - used):
            notes.append(f"{source} is not used by any node or output.")
        dynamic = {name for name, node in r["nodes"].items() if node["kind"] in ("tank", "cascade")}
        for name, sources in self.wiring().items():
            for source in sources:
                parent = source.partition(".")[0]
                if name in dynamic and parent in dynamic:
                    notes.append(
                        f"{name} receives the end-of-interval value of {parent} and holds it over "
                        "the interval. This discrete composition is not a continuous series of "
                        "tanks; use one 'cascade' node for that."
                    )
        return notes

    # ------------------------------------------------------------------- human-readable
    def describe(self) -> str:
        """Equations, dimensions, connections, parameters and warnings as text."""
        r = self._resolved
        signal = self.mode == "signal"
        lines = [f"{self.mode} graph, schema {r['schema_version']}, hash {self.hash[:12]}"]
        if signal:
            lines.append(f"time unit: {r['units']['time']}; no material balance is claimed")
            widths = self.widths()
            for name, entry in sorted(r["inputs"].items()):
                lines.append(f"input {name}: width {entry['width']}")
            for name, sources in self.wiring().items():
                node = r["nodes"][name]
                params = ", ".join(f"{k}={_short(v)}" for k, v in sorted(node["params"].items()))
                head = f"node {name}: {node['kind']}({params}) <- {', '.join(sources)}"
                lines.append(head)
                lines.append(f"    {SIGNAL_KINDS[node['kind']].equation}")
                detail = f"    width {widths[f'{name}.out']}, state size {self.state_size(name)}"
                if "initial" in node:
                    detail += f", initial {_short(node['initial'])}"
                lines.append(detail)
        else:
            units = ", ".join(f"{k} {v}" for k, v in r["units"].items())
            lines.append(f"units: {units}; concentration mol/L, conductance and flow L/s")
            lines.append(f"species: {', '.join(r['species'])}")
            for reaction in r["reactions"]:
                order = sum(reaction["reactants"].values())
                unit = "1/s" if order == 1 else f"mol^{1 - order} L^{order - 1} / s"
                left, right = (_side(reaction[side]) for side in ("reactants", "products"))
                lines.append(
                    f"reaction {reaction['id']}: {left} -> {right}, mass action, k in {unit}"
                )
            for name in sorted(r["nodes"]):
                node = r["nodes"][name]
                amounts = [c * node["volume"] for c in node["initial_c"]]
                lines.append(
                    f"node {name}: {node['kind']}, V={node['volume']:g} L, "
                    f"c(0)={_short(node['initial_c'])} mol/L, n(0)={_short(amounts)} mol, "
                    f"k={_short(node['k'])}"
                )
                lines.append(f"    {PHYSICAL_KINDS[node['kind']].equation}")
                if "feed" in node:
                    feed = node["feed"]
                    lines.append(
                        f"    feed F={feed['flow_rate']:g} L/s, "
                        f"c_in={_short(feed['concentration'])} mol/L"
                    )
            for edge in r["edges"]:
                passive = edge["kind"] == "passive"
                flux = "g (c_from - c_to)" if passive else "g c_from"
                arrow = "<->" if passive else "-->"
                lines.append(
                    f"edge {edge['from']} {arrow} {edge['to']}: {edge['kind']}, J = {flux}, "
                    f"g={_short(edge['conductance'])} L/s (solute only, no bulk liquid)"
                )
        for name in sorted(r["outputs"]):
            lines.append(f"output {name}: {', '.join(self.output_columns(name))}")
        lines.append(f"total state size: {self.state_size()}")
        for entry in r["trainable"]:
            lines.append(
                f"trainable: {entry['path']} ({entry['transform']}, init {_short(entry['init'])}); "
                "declared only, no method of this release fits it"
            )
        lines += [f"warning: {note}" for note in self.notes()]
        return "\n".join(lines)

    def to_mermaid(self) -> str:
        """The graph as Mermaid text. Rendering it needs no library here."""
        r, lines = self._resolved, ["flowchart LR"]
        if self.mode == "signal":
            for name, entry in sorted(r["inputs"].items()):
                lines.append(f'    i_{name}(["input {name}, width {entry["width"]}"])')
        for name in sorted(r["nodes"]):
            node = r["nodes"][name]
            if self.mode == "signal":
                params = ", ".join(f"{k} {_short(v)}" for k, v in sorted(node["params"].items()))
            else:
                params = f"V {node['volume']:g} L"
            lines.append(f'    n_{name}["{name}<br/>{node["kind"]} {params}"]')
        if self.mode == "signal":
            for name, sources in self.wiring().items():
                for source in sources:
                    lines.append(f"    {_mermaid_id(source)} --> n_{name}")
        else:
            for name in sorted(r["nodes"]):
                if "feed" in r["nodes"][name]:
                    lines.append(f'    f_{name}(["feed"]) --> n_{name} --> w_{name}(["outlet"])')
            for edge in r["edges"]:
                arrow = "<-->" if edge["kind"] == "passive" else "-->"
                lines.append(f"    n_{edge['from']} {arrow} n_{edge['to']}")
        for name in sorted(r["outputs"]):
            lines.append(f'    o_{name}[/"output {name}"/]')
            for source in dict.fromkeys(_mermaid_id(ref) for ref in r["outputs"][name]):
                lines.append(f"    {source} -.-> o_{name}")
        return "\n".join(lines) + "\n"


def _mermaid_id(reference: str) -> str:
    node, _, rest = reference.partition(".")
    return f"i_{rest}" if node == "input" else f"n_{node}"


def _short(value: Any) -> str:
    if isinstance(value, list):
        shown = [f"{item:g}" for item in value[:6]]
        return "[" + ", ".join(shown + ["..."] * (len(value) > 6)) + "]"
    return f"{value:g}"


def _side(coefficients: dict[str, int]) -> str:
    terms = [name if count == 1 else f"{count} {name}" for name, count in coefficients.items()]
    return " + ".join(terms) or "0"


# ------------------------------------------------------------------------------ module API
def from_dict(mapping: Mapping[str, Any]) -> Spec:
    """Validate a mapping and return a :class:`Spec`. Raises :class:`SpecError`."""
    return Spec(mapping)


def validate(mapping: Any) -> ValidationReport:
    """Check a mapping without raising; see ``report.ok`` and ``report.issues``."""
    if isinstance(mapping, Spec):
        return mapping.validate()
    try:
        written = plain(mapping)
    except TypeError as error:
        return ValidationReport([Issue("spec", type(mapping).__name__, str(error))])
    return ValidationReport(check(written)[1])


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SpecError([Issue(key, value, "each key once in a JSON object")])
        result[key] = value
    return result


def _no_constants(text: str) -> None:
    raise SpecError([Issue("spec", text, "finite numbers")])


def _parse(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except json.JSONDecodeError as error:
        raise SpecError([Issue("spec", error.msg, f"valid JSON (line {error.lineno})")]) from error


def load(path: str | Path) -> Spec:
    """Read a JSON file. Duplicate keys, NaN and Infinity are rejected."""
    return Spec(_parse(Path(path).read_text(encoding="utf-8")))


def _example_folder():
    return resources.files("birn.lab") / "examples"


def examples() -> list[str]:
    """Names accepted by :func:`example_mapping`. ``invalid_*`` entries fail on purpose."""
    return sorted(f.name[:-5] for f in _example_folder().iterdir() if f.name.endswith(".json"))


def example_mapping(name: str) -> dict[str, Any]:
    """The raw mapping of a bundled example, without validation."""
    if name not in examples():
        raise LabError(f"no example named {name!r}. {suggestion(name, examples())}")
    return _parse((_example_folder() / f"{name}.json").read_text(encoding="utf-8"))


def example(name: str) -> Spec:
    """A bundled example as a validated :class:`Spec`."""
    return Spec(example_mapping(name))
