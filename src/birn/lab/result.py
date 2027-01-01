"""Runs, their readable summary and their export."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax
import numpy as np

import birn
from birn.lab.errors import LabError, SpecError
from birn.lab.physical import default_solver, prepare_times, run_physical
from birn.lab.signal import prepare_inputs, prepare_steps, run_signal
from birn.lab.spec import Spec, canonical_json, from_dict
from birn.provenance import git_revision, run_metadata
from birn.solvers import SolverConfig

__all__ = ["BatchResult", "RunResult", "make_manifest", "run", "run_batch"]

EXPORT_SCHEMA = 1


def precision() -> str:
    return "float64" if jax.config.read("jax_enable_x64") else "float32"


PRECISION_NOTE = (
    "float32 precision. For reference accuracy call "
    'jax.config.update("jax_enable_x64", True) before creating any array.'
)


def arrays_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """SHA-256 of names, shapes, dtypes and little-endian bytes."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
        digest.update(f"{name}|{array.shape}|{array.dtype.str}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _revision() -> dict[str, Any]:
    """Git revision of the running code, or an explicit statement that there is none."""
    root = Path(birn.__file__).resolve().parents[2]
    if (root / ".git").exists() and (root / "src" / "birn").is_dir():
        revision = git_revision(root)
        if revision["sha"] != "unknown":
            return revision
    return {"sha": None, "dirty": None, "note": "installed package without a Git checkout"}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or "unavailable"


def make_manifest(**sections: Any) -> dict[str, Any]:
    """Environment and provenance. It holds no user name, path, token or data value."""
    metadata = run_metadata()
    metadata["git"] = _revision()
    return {
        "export_schema": EXPORT_SCHEMA,
        "birn_version": birn.__version__,
        "precision": precision(),
        "cpu": cpu_model(),
        **metadata,
        **sections,
    }


def claim_folder(path: str | Path, names: Sequence[str], overwrite: bool) -> Path:
    """Create the folder, refusing to replace earlier results unless asked."""
    folder = Path(path)
    present = [name for name in names if (folder / name).exists()]
    if present and not overwrite:
        raise FileExistsError(
            f"{folder} already holds {', '.join(present)}; choose another folder or pass "
            "overwrite=True"
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", "utf-8")


@dataclass(frozen=True)
class RunResult:
    """Outcome of :func:`run`.

    ``status`` is ``"ok"`` or ``"failed"``. ``outputs[name]`` has shape ``(rows, columns)`` with
    labels ``columns[name]``. ``time`` holds interval ends in signal mode and the requested
    times, initial state included, in physical mode.
    """

    status: str
    time: np.ndarray
    outputs: dict[str, np.ndarray]
    states: dict[str, np.ndarray]
    diagnostics: dict[str, Any]
    config: dict[str, Any]
    manifest: dict[str, Any]
    spec: Spec = field(repr=False)

    @property
    def columns(self) -> dict[str, list[str]]:
        return self.config["ordering"]["outputs"]

    def summary(self) -> str:
        d, signal = self.diagnostics, self.spec.mode == "signal"
        lines = [f"{self.spec.mode} run: {self.status}"]
        if d["failure"]:
            lines.append(f"failure: {d['failure']}")
        unit = self.spec.resolved()["units"]["time"]
        kind = "interval ends" if signal else "saved times, initial state included"
        lines.append(f"{len(self.time)} {kind}, last {self.time[-1]:g} ({unit})")
        lines[-1] += f", {self.manifest['precision']}"
        for name, columns in self.columns.items():
            last = ", ".join(
                f"{label}={value:.6g}"
                for label, value in zip(columns, self.outputs[name][-1], strict=True)
            )
            lines.append(f"output {name}, last row: {last}")
        if not signal and self.status == "ok":
            lines.append(
                f"solver {self.config['run']['solver']['method']}, {d['solver_steps']} steps; "
                f"balance error {d['balance_residual']:.1e} mol; "
                f"minimum concentration {d['min_concentration']:.3g} mol/L"
            )
            for node, species in d["inventory"].items():
                amounts = ", ".join(
                    f"{name} {v['start']:.6g} -> {v['end']:.6g}" for name, v in species.items()
                )
                lines.append(f"inventory {node} (mol): {amounts}")
        lines += [f"warning: {text}" for text in d["warnings"]]
        return "\n".join(lines)

    def export(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write the run to a folder.

        The inputs are identified by a hash and not written as such. Outputs and states may still
        reveal them: a delay stores past samples and an output may list an input.
        """
        names = (
            "config.json",
            "manifest.json",
            "summary.json",
            "outputs.csv",
            "states.npz",
            "architecture.mmd",
        )
        folder = claim_folder(path, names, overwrite)
        write_json(folder / "config.json", self.config)
        write_json(folder / "manifest.json", self.manifest)
        why = None
        if self.status != "ok":
            why = "not computed because the run failed"
        elif self.diagnostics.get("invariant_drift", 0.0) is None:
            why = "invariant_drift: an open graph, or one without conserved totals, has none"
        ranges = {
            f"{name}[{label}]": {"min": float(column.min()), "max": float(column.max())}
            for name, labels in self.columns.items()
            for label, column in zip(labels, self.outputs[name].T, strict=True)
            if np.all(np.isfinite(column))
        }
        summary = {
            "status": self.status,
            "rows": len(self.time),
            "output_units": "mol/L" if self.spec.mode == "physical" else "feature, no unit",
            "output_ranges": ranges,
            "diagnostics": self.diagnostics,
            "explanation_of_null": why,
            "text": self.summary(),
        }
        write_json(folder / "summary.json", summary)
        write_outputs(folder / "outputs.csv", [("0", self.time, self.outputs)], self.columns)
        axes = (
            {"amounts": ["time", "node", "species"], "concentrations": ["time", "node", "species"]}
            if self.spec.mode == "physical"
            else {name: ["interval end", "state"] for name in self.states}
        )
        np.savez(
            folder / "states.npz",
            time=self.time,
            axes=np.array(json.dumps(axes)),
            **{f"state_{name}": value for name, value in self.states.items()},
        )
        (folder / "architecture.mmd").write_text(self.spec.to_mermaid(), "utf-8")
        return folder


def write_outputs(path: Path, episodes, columns: Mapping[str, Sequence[str]]) -> None:
    """One row per episode and sample: identifiers, physical time, then the named columns."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        labels = [f"{name}[{label}]" for name, group in columns.items() for label in group]
        writer.writerow(["episode", "index", "time", *labels])
        for episode, times, outputs in episodes:
            table = np.concatenate([outputs[name] for name in columns], axis=1)
            for index, (moment, row) in enumerate(zip(times, table, strict=True)):
                values = [repr(float(v)) if np.isfinite(v) else "" for v in row]
                writer.writerow([episode, index, repr(float(moment)), *values])


def run(
    spec: Spec,
    inputs: Mapping[str, Any] | None = None,
    *,
    dt: Any = None,
    ts: Any = None,
    solver: SolverConfig | None = None,
) -> RunResult:
    """Simulate a graph.

    Signal mode needs ``inputs`` (one sequence per declared input) and ``dt`` (a positive
    number or one length per interval). Row ``j`` of every output is the value at the end of
    interval ``j`` and depends on input rows ``0..j`` only. Physical mode needs ``ts``, whose
    first entry is the time of the initial state.

    Invalid arguments raise :class:`LabError`. A solver that stops early does not raise: the
    result carries ``status="failed"`` and the reason.
    """
    if not isinstance(spec, Spec):
        raise LabError("run needs a Spec; build one with lab.from_dict, lab.load or lab.example")
    warnings = [] if precision() == "float64" else [PRECISION_NOTE]
    warnings += spec.notes()
    settings: dict[str, Any]
    if spec.mode == "signal":
        if ts is not None or solver is not None:
            raise LabError("signal graphs take dt, not ts or solver: their updates are exact")
        arrays = prepare_inputs(spec, inputs)
        steps = prepare_steps(dt, next(iter(arrays.values())).shape[0])
        n_rows = next(iter(arrays.values())).shape[0]
        lengths = np.broadcast_to(steps, (n_rows,))
        kinds = {node["kind"] for node in spec.resolved()["nodes"].values()}
        if "delay" in kinds and np.ptp(lengths) > 0:
            warnings.append("delay units count samples, but the intervals have unequal lengths")
        start = time.perf_counter()
        outputs, states = run_signal(spec, arrays, steps)
        seconds = time.perf_counter() - start
        success = all(np.all(np.isfinite(v)) for v in (*outputs.values(), *states.values()))
        failure = None if success else "non-finite values: a state overflowed"
        times = np.cumsum(lengths)
        diagnostics = {
            "state_ranges": {
                name: {"min": float(v.min()), "max": float(v.max())} for name, v in states.items()
            }
            if success
            else None
        }
        settings = {
            "dt": steps.tolist(),
            "inputs_sha256": arrays_digest(arrays),
            "input_shapes": {name: list(value.shape) for name, value in arrays.items()},
        }
    else:
        if inputs is not None or dt is not None:
            raise LabError(
                "physical graphs take ts, not inputs or dt: feeds are constant and belong to "
                "the spec (time-dependent feeds are not supported in this release)"
            )
        times = prepare_times(ts)
        solver = solver or default_solver()
        start = time.perf_counter()
        raw = run_physical(spec, times, solver)
        seconds = time.perf_counter() - start
        outputs, states, diagnostics = raw["outputs"], raw["states"], raw["diagnostics"]
        warnings += raw["warnings"]
        success = raw["success"]
        failure = (
            None
            if success
            else f"{solver.method} did not reach t = {times[-1]:g} within {solver.max_steps} steps "
            "or produced non-finite values; do not use this trajectory"
        )
        settings = {"ts": times.tolist(), "solver": dataclasses.asdict(solver)}
    diagnostics |= {"warnings": warnings, "failure": failure}
    config = {
        "spec": spec.resolved(),
        "spec_sha256": spec.hash,
        "ordering": spec.ordering(),
        "run": settings,
    }
    manifest = make_manifest(
        run_sha256=hashlib.sha256(canonical_json(config).encode()).hexdigest(),
        seconds=seconds,
        seconds_definition="wall time of this call, compilation included if it was needed",
        seeds=None,
    )
    status = "ok" if success else "failed"
    return RunResult(status, times, outputs, states, diagnostics, config, manifest, spec)


@dataclass(frozen=True)
class BatchResult:
    """One row per attempted case, including the invalid and failed ones."""

    rows: list[dict[str, Any]]
    results: dict[str, RunResult]

    def summary(self) -> str:
        counts = {
            s: sum(row["status"] == s for row in self.rows) for s in ("ok", "failed", "invalid")
        }
        head = f"{len(self.rows)} attempted, {counts['ok']} successful, "
        lines = [head + f"{counts['failed']} failed, {counts['invalid']} invalid"]
        for row in self.rows:
            detail = f": {row['message']}" if row["message"] else ""
            lines.append(f"  {row['case']}: {row['status']}{detail}")
        return "\n".join(lines)


def run_batch(cases: Mapping[str, Spec | Mapping[str, Any]], **arguments: Any) -> BatchResult:
    """Run several graphs with the same arguments and keep every outcome.

    ``cases`` may contain raw mappings: an invalid one becomes a row with its explanation.
    """
    rows, results = [], {}
    for name, case in cases.items():
        row = {"case": name, "status": "ok", "code": None, "message": None}
        try:
            result = run(case if isinstance(case, Spec) else from_dict(case), **arguments)
            results[name] = result
            if result.status != "ok":
                row |= {
                    "status": "failed",
                    "code": "solver",
                    "message": result.diagnostics["failure"],
                }
        except SpecError as error:
            message = "; ".join(str(issue) for issue in error.issues)
            row |= {"status": "invalid", "code": error.code, "message": message}
        except LabError as error:
            row |= {"status": "failed", "code": error.code, "message": str(error)}
        rows.append(row)
    return BatchResult(rows, results)
