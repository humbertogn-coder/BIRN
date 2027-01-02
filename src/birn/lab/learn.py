"""Fit a readout on a graph, evaluate it and compare it with controls.

By default the graph is a fixed reservoir and learning means solving one ridge regression per
target on its named outputs. With ``training=lab.Training()`` the ``trainable`` entries of the
graph are fitted too (:mod:`birn.lab.estimate`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from birn.lab.errors import LabError, SpecError
from birn.lab.estimate import Training, describe_estimate, train_graph
from birn.lab.result import (
    PRECISION_NOTE,
    claim_folder,
    make_manifest,
    precision,
    write_json,
    write_outputs,
)
from birn.lab.signal import prepare_inputs, prepare_steps, run_signal
from birn.lab.spec import Spec, from_dict
from birn.lab.validate import suggestion
from birn.readout import ridge_fit

__all__ = [
    "Case",
    "Comparison",
    "Dataset",
    "Episode",
    "Evaluation",
    "FittedModel",
    "Predictions",
    "Split",
    "Targets",
    "compare",
    "evaluate",
    "fit",
    "load_model",
]

MODEL_SCHEMA = 1
METHODS = ("ridge", "none", "mean")
METRICS = ("mae", "rmse", "nrmse")
Arrays = tuple[np.ndarray, ...]


# ------------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Episode:
    """Inputs of one independent sequence. States and delays restart at every episode."""

    id: str
    inputs: Mapping[str, Any]
    dt: Any = 1.0


@dataclass(frozen=True)
class Targets:
    """Labels of a split: one ``(T, p)`` array and one boolean mask per episode."""

    ids: tuple[str, ...]
    values: Arrays
    masks: Arrays
    names: tuple[str, ...]
    units: tuple[str, ...]


@dataclass(frozen=True)
class Predictions:
    """One ``(T, p)`` array per episode, in the order of ``ids``, at interval ends ``times``."""

    ids: tuple[str, ...]
    values: Arrays
    names: tuple[str, ...]
    times: Arrays


@dataclass(frozen=True)
class Split:
    """A collection of episodes. ``inputs`` carries no labels."""

    inputs: tuple[Episode, ...]
    targets: Targets

    @classmethod
    def from_arrays(
        cls,
        inputs: Sequence[Mapping[str, Any]],
        targets: Sequence[Any],
        *,
        target_names: Sequence[str],
        dt: Any = 1.0,
        ids: Sequence[str] | None = None,
        masks: Sequence[Any] | None = None,
        units: Sequence[str] | None = None,
    ) -> Split:
        """Build a split from lists with one entry per episode.

        ``targets[i]`` has shape ``(T, p)``. Entries where ``masks[i]`` is false are never used
        and may be NaN. ``dt`` is shared by all episodes: a scalar or one value per interval.
        """
        names = tuple(target_names)
        ids = tuple(ids) if ids is not None else tuple(str(i) for i in range(len(inputs)))
        units = tuple(units) if units is not None else ("",) * len(names)
        if not len(inputs) == len(targets) == len(ids) or not len(inputs):
            raise LabError("inputs, targets and ids need the same, nonzero number of episodes")
        if masks is not None and len(masks) != len(inputs):
            raise LabError("masks need one entry per episode")
        if len(set(ids)) != len(ids):
            raise LabError("episode ids must be unique")
        if not names or len(set(names)) != len(names) or len(units) != len(names):
            raise LabError("target_names must be unique, with one unit per target")
        values, checked = [], []
        for i, item in enumerate(targets):
            value = np.asarray(item, dtype=float)
            if value.ndim != 2 or value.shape[1] != len(names):
                raise LabError(
                    f"targets of episode {ids[i]}: shape {value.shape}; expected (T, {len(names)})"
                )
            mask = np.ones(value.shape, bool) if masks is None else np.asarray(masks[i])
            if mask.shape != value.shape or mask.dtype != bool:
                raise LabError(
                    f"mask of episode {ids[i]}: expected booleans of shape {value.shape}"
                )
            if not np.all(np.isfinite(value[mask])):
                raise LabError(f"targets of episode {ids[i]}: scored entries must be finite")
            values.append(value)
            checked.append(mask)
        episodes = tuple(Episode(i, dict(x), dt) for i, x in zip(ids, inputs, strict=True))
        return cls(episodes, Targets(ids, tuple(values), tuple(checked), names, units))


@dataclass(frozen=True)
class Dataset:
    """Three disjoint splits and a description of how they were generated."""

    name: str
    train: Split
    validation: Split
    test: Split
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        train, validation, test = (
            split.targets for split in (self.train, self.validation, self.test)
        )
        everything = [*train.ids, *validation.ids, *test.ids]
        if len(set(everything)) != len(everything):
            raise LabError("an episode may belong to one split only")
        if not train.names == validation.names == test.names:
            raise LabError("all splits need the same targets")


# ------------------------------------------------------------------------------- evaluation
def _score(metric: str, error: np.ndarray, truth: np.ndarray) -> tuple[float | None, str | None]:
    if metric == "mae":
        return float(np.mean(np.abs(error))), None
    rmse = float(np.sqrt(np.mean(error**2)))
    if metric == "rmse":
        return rmse, None
    spread = float(np.std(truth))
    if spread <= 1e-12 * max(1.0, float(np.max(np.abs(truth)))):
        return None, "undefined: the scored target is constant"
    return rmse / spread, None


@dataclass(frozen=True)
class Evaluation:
    """``rows``: pooled scores per target. ``episodes``: the same metrics per episode."""

    rows: list[dict[str, Any]]
    episodes: list[dict[str, Any]]

    def value(self, metric: str, target: str) -> float | None:
        for row in self.rows:
            if row["metric"] == metric and row["target"] == target:
                return row["value"]
        raise LabError(f"no score {metric!r} for target {target!r}")

    def summary(self) -> str:
        lines = []
        for row in self.rows:
            shown = "undefined" if row["value"] is None else f"{row['value']:.6g}"
            unit = f" {row['unit']}" if row["unit"] and row["metric"] != "nrmse" else ""
            note = f" ({row['note']})" if row["note"] else ""
            lines.append(f"{row['target']}: {row['metric']} {shown}{unit}, n={row['n']}{note}")
        return "\n".join(lines)


def evaluate(
    predictions: Predictions, targets: Targets, metrics: Sequence[str] = ("mae", "rmse")
) -> Evaluation:
    """Score unmasked entries only. ``nrmse`` is RMSE over the target's population deviation."""
    for metric in metrics:
        if metric not in METRICS:
            raise LabError(f"unknown metric {metric!r}. {suggestion(metric, METRICS)}")
    if predictions.ids != targets.ids or predictions.names != targets.names:
        raise LabError("predictions and targets must list the same episodes and targets in order")
    for ident, guess, truth in zip(targets.ids, predictions.values, targets.values, strict=True):
        if guess.shape != truth.shape:
            raise LabError(f"episode {ident}: predictions {guess.shape}, targets {truth.shape}")
    rows, episodes = [], []
    for column, (name, unit) in enumerate(zip(targets.names, targets.units, strict=True)):
        parts = []
        for ident, guess, truth, mask in zip(
            targets.ids, predictions.values, targets.values, targets.masks, strict=True
        ):
            keep = mask[:, column]
            parts.append((ident, guess[keep, column] - truth[keep, column], truth[keep, column]))
        pooled = (None, *(np.concatenate([part[i] for part in parts]) for i in (1, 2)))
        if not pooled[1].size:
            raise LabError(f"target {name}: no scored entry; every mask is false")
        for metric in metrics:
            for ident, error, truth in (pooled, *parts):
                if not error.size:
                    continue
                value, note = _score(metric, error, truth)
                record = {"target": name, "unit": unit, "metric": metric, "value": value}
                record |= {"n": int(error.size), "note": note}
                if ident is None:
                    rows.append(record)
                else:
                    episodes.append({"episode": ident} | record)
    return Evaluation(rows, episodes)


# ---------------------------------------------------------------------------------- fitting
@dataclass(frozen=True)
class FittedModel:
    """A graph and a linear readout per target. ``spec`` holds the fitted graph parameters.

    ``prediction = (features - mean) / scale @ weight + bias`` with arrays of shape
    ``(features, targets)``; features outside a target's selection have weight zero.
    """

    spec: Spec | None
    method: str
    alpha: float | None
    target_names: tuple[str, ...]
    target_units: tuple[str, ...]
    feature_names: tuple[str, ...]
    arrays: dict[str, np.ndarray]
    report: dict[str, Any]

    @property
    def estimates(self) -> list[dict[str, Any]]:
        """Trained parameters: ``path``, ``start``, ``value``, ``low``, ``high``, ``status``."""
        training = self.report.get("training")
        return [] if training is None else training["estimates"]

    def features(self, episode: Episode) -> np.ndarray:
        """Named outputs of the graph for one episode, shape ``(T, features)``."""
        return _features(self.spec, episode)

    def predict(self, inputs: Sequence[Episode]) -> Predictions:
        """Predict every episode from its inputs. Each one starts from the initial state."""
        values = []
        for episode in inputs:
            x = self.features(episode)
            if self.method != "none":
                a = self.arrays
                scaled = (x[:, :, None] - a["mean"]) / a["scale"]
                x = np.einsum("tfp,fp->tp", scaled, a["weight"]) + a["bias"]
            values.append(x)
        times = [
            np.cumsum(np.broadcast_to(np.asarray(episode.dt, dtype=float), (len(value),)))
            for episode, value in zip(inputs, values, strict=True)
        ]
        ids = tuple(episode.id for episode in inputs)
        return Predictions(ids, tuple(values), self.target_names, tuple(times))

    def summary(self) -> str:
        r = self.report
        lines = [f"{self.method} model for {', '.join(self.target_names)}"]
        if self.spec is not None:
            lines.append(f"graph {self.spec.hash[:12]}: {', '.join(self.feature_names)}")
        if self.alpha is not None:
            trials = f", chosen among {r['alpha_trials']} by validation" * (r["alpha_trials"] > 1)
            lines.append(f"alpha {self.alpha:g}{trials}")
        lines.append(
            f"{r['fitted_parameters']} fitted numbers, {r['state_size']} stored states, "
            f"{r['train_rows']} training rows"
        )
        if r.get("training"):
            good = sum(run["loss"] is not None for run in r["training"]["starts"])
            lines.append(
                f"{r['graph_parameters_fitted']} graph parameters trained; "
                f"{r['training']['starts_in_agreement']} of {good} usable starts reached this fit"
            )
            confidence = r["training"]["confidence"]
            lines += [describe_estimate(e, confidence) for e in r["training"]["estimates"]]
        if r["validation_rmse"]:
            scores = ", ".join(f"{k} {v:.6g}" for k, v in r["validation_rmse"].items())
            lines.append(f"validation RMSE: {scores}")
        lines += [f"note: {note}" for note in r["notes"]]
        return "\n".join(lines)

    def export(
        self,
        path: str | Path,
        *,
        predictions: Predictions | None = None,
        targets: Targets | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write a model that :func:`load_model` can read. Training data are not written.

        With ``predictions`` the folder also holds ``outputs.csv``; ``targets`` adds the
        references and whether each one is scored.
        """
        names = ["model.json", "parameters.npz", "manifest.json", "summary.json"]
        names += ["architecture.mmd"] * (self.spec is not None)
        names += ["outputs.csv"] * (predictions is not None)
        folder = claim_folder(path, names, overwrite)
        np.savez(folder / "parameters.npz", **self.arrays)
        digest = hashlib.sha256((folder / "parameters.npz").read_bytes()).hexdigest()
        model = {
            "model_schema": MODEL_SCHEMA,
            "method": self.method,
            "alpha": self.alpha,
            "targets": list(self.target_names),
            "units": list(self.target_units),
            "features": list(self.feature_names),
            "spec": None if self.spec is None else self.spec.resolved(),
            "spec_sha256": None if self.spec is None else self.spec.hash,
            "parameters_sha256": digest,
            "arrays": {name: list(value.shape) for name, value in self.arrays.items()},
            "prediction": "(features - mean) / scale @ weight + bias, per target",
            "report": self.report,
        }
        write_json(folder / "model.json", model)
        write_json(folder / "manifest.json", make_manifest(parameters_sha256=digest))
        write_json(folder / "summary.json", self.report | {"text": self.summary()})
        if self.spec is not None:
            (folder / "architecture.mmd").write_text(self.spec.to_mermaid(), "utf-8")
        if predictions is not None:
            tables = [{"prediction": value} for value in predictions.values]
            columns = {"prediction": list(predictions.names)}
            if targets is not None:
                if targets.ids != predictions.ids or targets.names != predictions.names:
                    raise LabError("predictions and targets must list the same episodes")
                for table, value, mask in zip(tables, targets.values, targets.masks, strict=True):
                    table |= {"target": value, "scored": mask.astype(float)}
                columns |= {name: list(targets.names) for name in ("target", "scored")}
            episodes = zip(predictions.ids, predictions.times, tables, strict=True)
            write_outputs(folder / "outputs.csv", episodes, columns)
        return folder


def _features(spec: Spec | None, episode: Episode) -> np.ndarray:
    if spec is None:
        return np.zeros((len(next(iter(episode.inputs.values()))), 0))
    arrays = prepare_inputs(spec, episode.inputs)
    steps = prepare_steps(episode.dt, len(next(iter(arrays.values()))))
    outputs, _ = run_signal(spec, arrays, steps)
    return np.concatenate([outputs[name] for name in sorted(outputs)], axis=1)


def _selection(spec: Spec, select, targets: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Feature labels and a boolean ``(features, targets)`` table of the allowed ones."""
    ordering = spec.ordering()["outputs"]
    labels = [(name, label) for name, columns in ordering.items() for label in columns]
    allowed = np.ones((len(labels), len(targets)), bool)
    for target, names in (select or {}).items():
        if target not in targets:
            raise LabError(f"select: unknown target {target!r}. {suggestion(target, targets)}")
        for name in names:
            if name not in ordering:
                raise LabError(f"select: unknown output {name!r}. {suggestion(name, ordering)}")
        if not names:
            raise LabError(f"select: target {target!r} needs at least one output")
        allowed[:, list(targets).index(target)] = [name in names for name, _ in labels]
    return [f"{name}[{label}]" for name, label in labels], allowed


def _rows(features: Arrays, targets: Targets, column: int) -> tuple[np.ndarray, np.ndarray]:
    """Unmasked training rows of one target."""
    keep = [mask[:, column] for mask in targets.masks]
    for ident, f, k in zip(targets.ids, features, keep, strict=True):
        if len(f) != len(k):
            raise LabError(f"episode {ident}: {len(f)} input samples but {len(k)} target rows")
    x = np.concatenate([f[k] for f, k in zip(features, keep, strict=True)])
    y = np.concatenate([v[k, column] for v, k in zip(targets.values, keep, strict=True)])
    if not y.size:
        raise LabError(f"target {targets.names[column]}: no training row; every mask is false")
    return x, y


def _solve(
    features: Arrays, targets: Targets, allowed: np.ndarray, alpha: float
) -> dict[str, np.ndarray]:
    """Minimize ``SSE + alpha * |w|^2`` per target on features standardized by training rows."""
    shape = allowed.shape
    arrays = {"mean": np.zeros(shape), "scale": np.ones(shape), "weight": np.zeros(shape)}
    arrays["bias"] = np.zeros(shape[1])
    for column, chosen in enumerate(allowed.T):
        x, y = _rows(features, targets, column)
        if chosen.any():
            # ridge_fit penalizes alpha * n * |w|^2; dividing by n gives the objective above.
            head = ridge_fit(jnp.asarray(x[:, chosen]), jnp.asarray(y[:, None]), alpha / len(y))
            for name in ("mean", "scale", "weight"):
                arrays[name][chosen, column] = np.asarray(head[name]).reshape(-1)
            arrays["bias"][column] = float(head["bias"][0])
        else:
            arrays["bias"][column] = y.mean()
    if not all(np.all(np.isfinite(value)) for value in arrays.values()):
        raise LabError("the ridge solution is not finite; increase alpha or rescale the features")
    return arrays


def _candidates(alpha: float | Sequence[float]) -> list[float]:
    values = sorted({float(a) for a in np.atleast_1d(np.asarray(alpha, dtype=float))})
    if not values or not all(math.isfinite(a) and a > 0 for a in values):
        raise LabError("alpha must be positive and finite")
    return values


def fit(
    spec: Spec | None,
    *,
    train: Split,
    validation: Split | None = None,
    method: str = "ridge",
    alpha: float | Sequence[float] = 1e-3,
    seed: int | None = None,
    select: Mapping[str, Sequence[str]] | None = None,
    training: Training | None = None,
) -> FittedModel:
    """Fit a readout on the outputs of a signal graph.

    ``method``

    * ``"ridge"``: one linear head per target, minimizing ``SSE + alpha * |w|^2`` on features
      standardized with training rows. The intercept is not penalized.
    * ``"none"``: nothing is fitted; the output columns of the graph are the predictions.
    * ``"mean"``: training mean of each target; ``spec`` must be ``None``.

    Several ``alpha`` values are resolved with the mean validation RMSE over targets (a tie goes
    to the smaller value). ``select`` restricts a target to some named outputs.

    The parameters of the graph change only if ``training`` is given. Its ``trainable`` entries
    are then fitted to the training split together with the readout, and ``model.estimates`` gives
    each value with an interval, or says that the data do not fix it. ``spec`` itself is never
    modified: the fitted graph is ``model.spec``. ``model.report["notes"]`` lists arguments
    without effect.
    """
    if method not in METHODS:
        raise LabError(f"unknown method {method!r}. {suggestion(method, METHODS)}")
    targets = train.targets
    names = targets.names
    if validation is not None and validation.targets.names != names:
        raise LabError("training and validation splits need the same targets")
    if method == "mean":
        if spec is not None:
            raise LabError("method 'mean' ignores the inputs; pass spec=None")
        labels, allowed = [], np.zeros((0, len(names)), bool)
    elif not isinstance(spec, Spec) or spec.mode != "signal":
        raise LabError(f"method {method!r} needs a signal graph")
    else:
        labels, allowed = _selection(spec, select, names)
    if method != "ridge" and select:
        raise LabError(f"method {method!r} has no readout to select features for")
    if method == "none" and len(labels) != len(names):
        raise LabError(f"method 'none' needs {len(names)} output columns, got {len(labels)}")

    if training is not None and method == "mean":
        raise LabError("method 'mean' has no graph to train")

    def build(graph, arrays, alpha, report):
        units = targets.units
        return FittedModel(graph, method, alpha, names, units, tuple(labels), arrays, report)

    def attempt(a: float):
        """Fitted graph, readout and training report for one penalty."""
        graph, trained = spec, None
        if training is not None:
            graph, trained = train_graph(
                spec,
                train.inputs,
                targets,
                allowed=allowed,
                head=method == "ridge",
                alpha=a,
                training=training,
                seed=seed or 0,
            )
        if method == "none":
            return graph, {}, trained
        features = tuple(_features(graph, episode) for episode in train.inputs)
        return graph, _solve(features, targets, allowed, a), trained

    trials = _candidates(alpha) if method == "ridge" else []
    if len(trials) > 1 and validation is None:
        raise LabError("choosing among several alpha values needs a validation split")
    attempts = [attempt(a) for a in trials or [1.0]]
    winner = 0
    if len(attempts) > 1:
        scores = []
        for a, (graph, arrays, _) in zip(trials, attempts, strict=True):
            guess = build(graph, arrays, a, {}).predict(validation.inputs)
            errors = evaluate(guess, validation.targets, ["rmse"])
            scores.append(float(np.mean([row["value"] for row in errors.rows])))
        winner = int(np.argmin(scores))  # the first of equal scores has the smallest alpha
    graph, arrays, trained = attempts[winner]
    chosen = trials[winner] if trials else None

    notes = [] if precision() == "float64" else [PRECISION_NOTE]
    if seed is not None and (training is None or training.starts == 1):
        notes.append(f"seed {seed} has no effect: this fit is deterministic")
    if training is None and spec is not None and spec.resolved()["trainable"]:
        notes.append(
            "trainable entries keep their values; pass training=lab.Training() to fit them"
        )
    if trained is not None:
        notes += trained["notes"]
    if validation is None:
        notes.append("no validation split was given")
    elif len(trials) <= 1:
        notes.append("the validation split is scored but did not influence the fit")
    fitted = {"ridge": int(allowed.sum()) + len(names), "mean": len(names), "none": 0}[method]
    n_graph = 0 if trained is None else len(trained["estimates"])
    report: dict[str, Any] = {
        "method": method,
        "alpha": chosen,
        "alpha_trials": len(trials),
        "fitted_parameters": fitted + n_graph,
        "graph_parameters_fitted": n_graph,
        "state_size": 0 if spec is None else spec.state_size(),
        "features": len(labels),
        "train_rows": int(sum(mask.any(axis=1).sum() for mask in targets.masks)),
        "feature_scaling": "standardized with scored training rows" if method == "ridge" else None,
        "validation_rmse": None,
        "training": trained,
        "notes": notes,
    }
    model = build(graph, arrays, chosen, report)
    if validation is not None:
        scored = evaluate(model.predict(validation.inputs), validation.targets, ["rmse"])
        report["validation_rmse"] = {row["target"]: row["value"] for row in scored.rows}
    return model


def load_model(path: str | Path) -> FittedModel:
    """Read a folder written by :meth:`FittedModel.export`, verifying schema, hashes, shapes."""
    folder = Path(path)
    try:
        model = json.loads((folder / "model.json").read_text("utf-8"))
        blob = (folder / "parameters.npz").read_bytes()
    except (OSError, json.JSONDecodeError) as error:
        raise LabError(f"{folder} does not hold a readable exported model: {error}") from error
    if model.get("model_schema") != MODEL_SCHEMA:
        raise LabError(f"model schema {model.get('model_schema')!r}; this version reads 1")
    if hashlib.sha256(blob).hexdigest() != model["parameters_sha256"]:
        raise LabError("parameters.npz does not match the hash stored in model.json")
    with np.load(folder / "parameters.npz", allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    spec = None if model["spec"] is None else from_dict(model["spec"])
    if spec is not None:
        if spec.hash != model["spec_sha256"]:
            raise LabError("the stored graph does not match its hash")
        if _selection(spec, None, model["targets"])[0] != model["features"]:
            raise LabError("the stored feature names do not match the graph")
    if model["method"] != "none":
        shape = (len(model["features"]), len(model["targets"]))
        expected = {"mean": shape, "scale": shape, "weight": shape, "bias": shape[1:]}
        if {name: value.shape for name, value in arrays.items()} != expected:
            raise LabError(f"the stored readout does not have shape {shape}")
    labels = (tuple(model[key]) for key in ("targets", "units", "features"))
    return FittedModel(spec, model["method"], model["alpha"], *labels, arrays, model["report"])


# ------------------------------------------------------------------------------- comparison
@dataclass(frozen=True)
class Case:
    """One configuration to compare. ``spec`` may be a raw mapping: its errors become rows."""

    spec: Spec | Mapping[str, Any] | None
    method: str = "ridge"
    alpha: float | Sequence[float] = 1e-3
    select: Mapping[str, Sequence[str]] | None = None
    training: Training | None = None


@dataclass(frozen=True)
class Comparison:
    """``rows`` holds one record per attempted case and seed, whatever its outcome."""

    rows: list[dict[str, Any]]
    episodes: list[dict[str, Any]]
    targets: tuple[str, ...]
    metrics: tuple[str, ...]
    metadata: dict[str, Any]

    def summary(self, split: str = "test") -> str:
        """Table of one split, in the order of the cases. Nothing is ranked."""
        columns = [f"{target} {metric}" for target in self.targets for metric in self.metrics]
        width = max([4, *(len(row["case"]) for row in self.rows)])
        good = sum(row["status"] == "ok" for row in self.rows)
        lines = [f"{len(self.rows)} attempted, {good} successful; {split} split"]
        lines.append(f"{'case':<{width}}   fitted   stored  " + "  ".join(columns))
        for row in self.rows:
            if row["status"] != "ok":
                lines.append(f"{row['case']:<{width}}  {row['status']}: {row['message']}")
                continue
            cells = []
            for column in columns:
                value = row["scores"][split][column]
                shown = "undefined" if value is None else f"{value:.3g}"
                cells.append(f"{shown:>{len(column)}}")
            sizes = f"{row['fitted_parameters']:>7}  {row['state_size']:>7}"
            lines.append(f"{row['case']:<{width}}  {sizes}  " + "  ".join(cells))
        return "\n".join(lines)

    def paired(self, case: str, reference: str, metric: str, target: str) -> dict[str, Any]:
        """Per-episode difference ``case - reference`` on the test split, first seed."""
        scores: dict[str, dict[str, float]] = {case: {}, reference: {}}
        for row in self.episodes:
            wanted = (row["split"], row["metric"], row["target"]) == ("test", metric, target)
            if wanted and row["case"] in scores and row["value"] is not None:
                scores[row["case"]].setdefault(row["episode"], row["value"])
        shared = [episode for episode in scores[reference] if episode in scores[case]]
        if not shared:
            raise LabError(f"no test episode has {metric} of {target} for {case} and {reference}")
        differences = [scores[case][e] - scores[reference][e] for e in shared]
        return {
            "episodes": shared,
            "differences": differences,
            "mean": float(np.mean(differences)),
            "lower_in": sum(value < 0 for value in differences),
        }

    def export(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write every attempted row, the per-episode scores and a manifest."""
        names = ("comparison.csv", "comparison_episodes.csv", "comparison.json", "manifest.json")
        folder = claim_folder(path, names, overwrite)
        flat = []
        for row in self.rows:
            entry = {k: v for k, v in row.items() if k not in ("scores", "notes", "estimates")}
            for split in ("validation", "test"):
                scores = (row["scores"] or {}).get(split, {})
                for target in self.targets:
                    for metric in self.metrics:
                        entry[f"{split} {target} {metric}"] = scores.get(f"{target} {metric}")
            flat.append(entry)
        _write_table(folder / "comparison.csv", flat)
        _write_table(folder / "comparison_episodes.csv", self.episodes)
        write_json(folder / "comparison.json", {"rows": self.rows, "metadata": self.metadata})
        write_json(folder / "manifest.json", make_manifest(**self.metadata))
        return folder


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in row.items()} for row in rows)


def _attempt(case: Case, data: Dataset, seed, metrics) -> tuple[dict, dict[str, Evaluation]]:
    spec = from_dict(case.spec) if isinstance(case.spec, Mapping) else case.spec
    options = {"method": case.method, "alpha": case.alpha, "select": case.select, "seed": seed}
    options["training"] = case.training
    start = time.perf_counter()
    model = fit(spec, train=data.train, validation=data.validation, **options)
    fitted = time.perf_counter()
    predicted = model.predict(data.test.inputs)
    first = time.perf_counter()
    model.predict(data.test.inputs)
    warm = time.perf_counter()
    guess = model.predict(data.validation.inputs)
    evaluations = {
        "validation": evaluate(guess, data.validation.targets, metrics),
        "test": evaluate(predicted, data.test.targets, metrics),
    }
    keys = ("alpha", "alpha_trials", "features", "fitted_parameters", "state_size", "notes")
    row = {key: model.report[key] for key in (*keys, "graph_parameters_fitted")}
    row["estimates"] = model.estimates
    row |= {"fit_s": fitted - start, "first_predict_s": first - fitted}
    row |= {"warm_predict_s": warm - first}
    row["scores"] = {
        split: {f"{r['target']} {r['metric']}": r["value"] for r in evaluation.rows}
        for split, evaluation in evaluations.items()
    }
    return row, evaluations


def compare(
    cases: Mapping[str, Case | Spec],
    *,
    data: Dataset,
    seeds: Sequence[int | None] = (None,),
    metrics: Sequence[str] = ("mae", "rmse"),
) -> Comparison:
    """Fit every case on ``data.train``, tune on ``data.validation`` and score both other splits.

    A case that is invalid or fails keeps its row, with a code and a message and without scores.
    Choose between cases with the validation columns: the test columns are for reporting.
    """
    empty = ("alpha", "alpha_trials", "features", "fitted_parameters", "graph_parameters_fitted")
    empty += ("state_size", "estimates")
    empty += ("fit_s", "first_predict_s", "warm_predict_s", "scores")
    rows, episodes = [], []
    for name, given in cases.items():
        case = given if isinstance(given, Case) else Case(given)
        for seed in seeds:
            row = {"case": name, "seed": seed, "status": "ok", "code": None, "message": None}
            row |= {"method": case.method} | dict.fromkeys(empty) | {"notes": []}
            rows.append(row)
            try:
                outcome, evaluations = _attempt(case, data, seed, metrics)
            except SpecError as error:
                message = "; ".join(str(issue) for issue in error.issues)
                row |= {"status": "invalid", "code": error.code, "message": message}
                continue
            except (LabError, ArithmeticError, ValueError, TypeError, RuntimeError) as error:
                code = error.code if isinstance(error, LabError) else type(error).__name__
                row |= {"status": "failed", "code": code, "message": str(error)}
                continue
            row |= outcome
            for split, evaluation in evaluations.items():
                head = {"case": name, "seed": seed, "split": split}
                episodes += [head | record for record in evaluation.episodes]
    splits = {"train": data.train, "validation": data.validation, "test": data.test}
    metadata = {
        "dataset": data.name,
        "dataset_metadata": data.metadata,
        "split_ids": {name: list(split.targets.ids) for name, split in splits.items()},
        "metric_definitions": {
            "mae": "mean absolute error over scored entries",
            "rmse": "root mean squared error over scored entries",
            "nrmse": "rmse / population standard deviation of the scored target",
        },
        "timing_definitions": {
            "fit_s": "features, regression, alpha choice and validation; includes compilation",
            "first_predict_s": "first prediction of the test split",
            "warm_predict_s": "the same prediction repeated",
        },
    }
    return Comparison(rows, episodes, data.train.targets.names, tuple(metrics), metadata)
