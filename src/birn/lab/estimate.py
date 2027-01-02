"""Estimate the trainable parameters of a signal graph, and say how well the data fix them.

The entries of ``spec["trainable"]`` are adjusted by Levenberg-Marquardt (Optimistix) on training
rows. With a ridge readout the head is solved exactly inside the residuals (variable projection,
``docs/MATHEMATICS.md`` §10), so the optimizer only sees the graph parameters. Each parameter
then gets a profile interval: the connected range of values, around the estimate, that fit as
well as the best ones once every other number is fitted again. A range without an end on one side
is reported as such. ``docs/MATHEMATICS.md`` §16 has the equations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from birn.lab.errors import LabError
from birn.lab.signal import _compile, compile_signal, prepare_inputs, prepare_steps, structure_key
from birn.lab.spec import Spec
from birn.lab.validate import parse_path
from birn.readout import ridge_fit, ridge_predict

__all__ = ["Training", "train_graph"]

TOLERANCE = 1e-9
SEARCH = math.log(1e4)  # limits are searched up to a factor 1e4 away from the estimate


@dataclass(frozen=True)
class Training:
    """Settings for fitting the ``trainable`` entries of a graph with :func:`birn.lab.fit`.

    starts:
        Number of starting points. The first one is the ``init`` of each entry (by default its
        current value); the others are drawn around it with the ``seed`` of ``fit``. A loss can
        have several local optima, above all when the graph does not match the process. The
        summary says how many starts reached the reported fit.
    max_steps:
        Levenberg-Marquardt steps allowed per start.
    confidence:
        Nominal level of the reported intervals; ``None`` skips them.
    noise:
        Known standard deviation of the targets: one number, or one per target. Without it the
        level is estimated from the residuals.
    """

    starts: int = 20
    max_steps: int = 100
    confidence: float | None = 0.95
    noise: float | Sequence[float] | None = None

    def __post_init__(self) -> None:
        for name in ("starts", "max_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise LabError(f"Training.{name} must be a positive integer, got {value!r}")
        if self.confidence is not None and not 0.0 < self.confidence < 1.0:
            raise LabError("Training.confidence must lie between 0 and 1, or be None")
        if self.noise is not None:
            noise = np.atleast_1d(np.asarray(self.noise, dtype=float))
            if noise.ndim != 1 or not np.all(np.isfinite(noise)) or np.any(noise <= 0):
                raise LabError("Training.noise must be positive, one number or one per target")


class _Slot(NamedTuple):
    """One trainable entry inside the flat vector of unconstrained numbers."""

    path: str
    node: str
    key: str
    start: int
    size: int
    scalar: bool
    transform: str


class _Problem(NamedTuple):
    """Jitted functions of ``(vector, data)``, shared by all fits with the same structure."""

    solve: Callable
    loss: Callable
    hessian: Callable


# ------------------------------------------------------------------------------- transforms
def _to_value(transform: str, raw, low, high, xp=jnp):
    if transform == "softplus":
        return jax.nn.softplus(raw) if xp is jnp else float(np.logaddexp(raw, 0.0))
    if transform == "bounded":
        sigmoid = jax.nn.sigmoid(raw) if xp is jnp else 1.0 / (1.0 + math.exp(-raw))
        return low + (high - low) * sigmoid
    return jax.nn.softmax(raw) if transform == "softmax" else raw


def _to_raw(transform: str, value: np.ndarray, low: float, high: float) -> np.ndarray:
    if transform == "softplus":
        return value + np.log(-np.expm1(-value))
    if transform == "bounded":
        share = (value - low) / (high - low)
        return np.log(share) - np.log1p(-share)
    return np.log(value) if transform == "softmax" else value


def _slots(spec: Spec) -> tuple[_Slot, ...]:
    slots, start = [], 0
    for entry in spec.resolved()["trainable"]:
        _, node, _, key = parse_path(entry["path"])
        scalar = not isinstance(entry["init"], list)
        size = 1 if scalar else len(entry["init"])
        slots.append(_Slot(entry["path"], node, key, start, size, scalar, entry["transform"]))
        start += size
    return tuple(slots)


def _bounds(spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bound of every component; only meaningful for ``bounded`` entries."""
    low, high = [], []
    for entry, slot in zip(spec.resolved()["trainable"], _slots(spec), strict=True):
        limits = entry.get("bounds", [0.0, 1.0])
        low += [limits[0]] * slot.size
        high += [limits[1]] * slot.size
    return np.array(low), np.array(high)


def _starting_points(spec: Spec, count: int, seed: int) -> list[np.ndarray]:
    """Unconstrained vectors: the declared start, then random ones around it."""
    low, high = _bounds(spec)
    entries = spec.resolved()["trainable"]
    generator = np.random.default_rng(seed)
    points = []
    for number in range(count):
        parts = []
        for entry, slot in zip(entries, _slots(spec), strict=True):
            value = np.atleast_1d(np.asarray(entry["init"], dtype=float))
            a, b = low[slot.start], high[slot.start]
            if number:
                if slot.transform == "softplus":  # within a factor of ten
                    value = value * 10.0 ** generator.uniform(-1.0, 1.0, slot.size)
                elif slot.transform == "bounded":
                    value = a + (b - a) * generator.uniform(0.02, 0.98, slot.size)
                elif slot.transform == "softmax":
                    value = generator.dirichlet(np.ones(slot.size)) * 0.98 + 0.02 / slot.size
                else:
                    value = value + generator.standard_normal(slot.size)
            parts.append(_to_raw(slot.transform, value, a, b))
        points.append(np.concatenate(parts))
    return points


# ------------------------------------------------------------------------------- the problem
@lru_cache(maxsize=32)
def _problem(
    structure: str, slots: tuple[_Slot, ...], allowed: tuple[tuple[int, ...], ...], head: bool
) -> _Problem:
    """Residuals, their minimizer and curvature for one structure.

    ``allowed[k]`` lists the feature columns of target ``k``. ``data["held"]`` marks components
    that stay at ``data["fixed"]``, which is how one compiled solver serves the profiles too.
    """
    graph = _compile(structure)

    def residuals(vector, data):
        raw = jnp.where(data["held"], data["fixed"], vector)
        params = {name: dict(values) for name, values in data["params"].items()}
        for slot in slots:
            part = raw[slot.start : slot.start + slot.size]
            low, high = data["low"][slot.start], data["high"][slot.start]
            value = _to_value(slot.transform, part, low, high)
            params[slot.node][slot.key] = value[0] if slot.scalar else value

        def features(inputs, dt):
            outputs, _, _ = graph(params, data["initial"], inputs, dt)
            return jnp.concatenate([outputs[name] for name in sorted(outputs)], axis=1)

        blocks = [jax.vmap(features)(inputs, dt) for inputs, dt in data["groups"]]
        table = jnp.concatenate([block.reshape(-1, block.shape[-1]) for block in blocks])
        parts = []
        for columns, rows, y, scale in zip(
            allowed, data["rows"], data["y"], data["scale"], strict=True
        ):
            x = table[rows][:, jnp.array(columns)]
            if head:
                fitted = ridge_fit(x, y[:, None], data["alpha"] / y.shape[0])
                parts.append((ridge_predict(fitted, x)[:, 0] - y) / scale)
                parts.append(jnp.sqrt(data["alpha"]) * fitted["weight"][:, 0] / scale)
            else:
                parts.append((x[:, 0] - y) / scale)
        return jnp.concatenate(parts)

    def loss(vector, data):
        return jnp.sum(residuals(vector, data) ** 2)

    def solve(vector, data, max_steps):
        solution = optx.least_squares(
            residuals,
            optx.LevenbergMarquardt(rtol=TOLERANCE, atol=TOLERANCE),
            vector,
            args=data,
            max_steps=max_steps,
            throw=False,
        )
        converged = solution.result == optx.RESULTS.successful
        value = jnp.where(data["held"], data["fixed"], solution.value)
        return value, loss(value, data), solution.stats["num_steps"], converged

    def hessian(vector, data):
        jacobian = jax.jacfwd(residuals)(vector, data)
        return jacobian.T @ jacobian

    return _Problem(jax.jit(solve, static_argnums=2), jax.jit(loss), jax.jit(hessian))


def _prepare(spec: Spec, episodes, targets, scale: np.ndarray, alpha: float) -> dict[str, Any]:
    """Arrays for the residuals. Episodes of equal shape are stacked and evaluated together."""
    program = compile_signal(spec)
    groups: dict[tuple, list[tuple[int, dict, np.ndarray]]] = {}
    for position, episode in enumerate(episodes):
        arrays = prepare_inputs(spec, episode.inputs)
        length = len(next(iter(arrays.values())))
        if length != len(targets.values[position]):
            raise LabError(
                f"episode {episode.id}: {length} input samples but "
                f"{len(targets.values[position])} target rows"
            )
        steps = prepare_steps(episode.dt, length)
        groups.setdefault((length, steps.ndim), []).append((position, arrays, steps))
    order = [position for members in groups.values() for position, _, _ in members]
    masks = np.concatenate([targets.masks[position] for position in order])
    values = np.concatenate([targets.values[position] for position in order])
    size = sum(slot.size for slot in _slots(spec))
    low, high = _bounds(spec)
    return {
        "params": program.params,
        "initial": program.initial,
        "groups": [
            (
                {
                    name: jnp.asarray(np.stack([m[1][name] for m in members]))
                    for name in members[0][1]
                },
                jnp.asarray(np.stack([m[2] for m in members])),
            )
            for members in groups.values()
        ],
        "rows": [jnp.asarray(np.flatnonzero(column)) for column in masks.T],
        "y": [jnp.asarray(values[masks[:, k], k]) for k in range(masks.shape[1])],
        "scale": jnp.asarray(scale),
        "alpha": jnp.asarray(alpha),
        "low": jnp.asarray(low),
        "high": jnp.asarray(high),
        "held": jnp.zeros(size, bool),
        "fixed": jnp.zeros(size),
    }


# --------------------------------------------------------------------------------- intervals
class _Axis(NamedTuple):
    """Search coordinate of one component: log, logit or the value itself."""

    transform: str
    low: float
    high: float
    unit: float

    def coordinate(self, raw: float) -> float:
        if self.transform == "softplus":
            return math.log(max(_to_value("softplus", raw, 0, 0, np), 1e-300))
        return raw / self.unit

    def raw(self, coordinate: float) -> float:
        if self.transform == "softplus":
            return float(_to_raw("softplus", np.float64(math.exp(coordinate)), 0, 0))
        return coordinate * self.unit

    def value(self, coordinate: float) -> float:
        return float(_to_value(self.transform, self.raw(coordinate), self.low, self.high, np))

    def reach(self, origin: float, side: int) -> float:
        """Farthest coordinate tried. For bounds: a share of 1e-4 away from the bound."""
        if self.transform == "bounded":
            return side * max(SEARCH, abs(origin) + 1e-6)
        return origin + side * (SEARCH if self.transform == "softplus" else 1e4)


def _limit(axis: _Axis, origin: float, step: float, side: int, excess) -> float | None:
    """Coordinate where the profile first exceeds the threshold, or ``None`` if it never does."""
    from scipy.optimize import brentq

    inner, end = origin, axis.reach(origin, side)
    while True:
        outer = origin + side * step
        last = (outer - end) * side >= 0
        outer = end if last else outer
        if excess(outer) > 0:
            return brentq(excess, inner, outer, xtol=1e-4 * abs(outer - origin), rtol=1e-12)
        if last:
            return None
        inner, step = outer, 2.0 * step


def _status(low: float | None, high: float | None) -> str:
    if low is None and high is None:
        return "not determined"
    if high is None:
        return "lower limit only"
    return "upper limit only" if low is None else "determined"


def _intervals(problem, data, best, best_loss, threshold, slots, max_steps):
    """``(estimates, better)``: one record per component, or a better optimum found on the way."""
    hessian = np.asarray(problem.hessian(best, data))
    spread = np.sqrt(np.clip(np.diag(np.linalg.pinv(hessian)), 0.0, None) * threshold)
    low, high = np.asarray(data["low"]), np.asarray(data["high"])
    records = []
    for slot in slots:
        for part in range(slot.size):
            k = slot.start + part
            label = slot.path if slot.scalar else f"{slot.path}[{part}]"
            record = {"path": label, "transform": slot.transform, "low": None, "high": None}
            records.append(record)
            if slot.transform == "softmax":
                record["status"] = "interval not computed"
                continue
            raw = float(best[k])
            unit = max(abs(raw), 1e-3) if slot.transform == "identity" else 1.0
            axis = _Axis(slot.transform, float(low[k]), float(high[k]), unit)
            origin = axis.coordinate(raw)
            # Linear estimate of the distance to the limit, in the search coordinate.
            nearby = axis.coordinate(raw + 1e-6 * unit)
            first = float(spread[k]) * abs(nearby - origin) / (1e-6 * unit)
            first = min(max(first, 1e-10), 0.5) if math.isfinite(first) and first > 0 else 0.5
            held = data | {"held": data["held"].at[k].set(True)}
            warm = {"vector": best}

            def excess(coordinate, k=k, axis=axis, held=held, warm=warm):
                fixed = held | {"fixed": held["fixed"].at[k].set(axis.raw(coordinate))}
                if len(best) == 1:
                    value = float(problem.loss(fixed["fixed"], fixed))
                else:
                    vector, value, _, _ = problem.solve(warm["vector"], fixed, max_steps)
                    value = float(value)
                    if math.isfinite(value):
                        warm["vector"] = vector
                if not math.isfinite(value):
                    return math.inf
                if value < best_loss - 1e-3 * threshold:
                    better = warm["vector"].at[k].set(axis.raw(coordinate))
                    raise _Better(better)
                return value - best_loss - threshold

            for name, side in (("low", -1), ("high", 1)):
                warm["vector"] = best
                coordinate = _limit(axis, origin, first, side, excess)
                record[name] = None if coordinate is None else axis.value(coordinate)
            record["status"] = _status(record["low"], record["high"])
    return records


class _Better(Exception):
    """A profile found a lower loss than the supposed optimum; restart from there."""

    def __init__(self, vector):
        super().__init__("better optimum")
        self.vector = vector


# ------------------------------------------------------------------------------ entry point
def train_graph(
    spec: Spec,
    episodes: Sequence[Any],
    targets: Any,
    *,
    allowed: np.ndarray,
    head: bool,
    alpha: float,
    training: Training,
    seed: int,
) -> tuple[Spec, dict[str, Any]]:
    """Return the graph with fitted values and a report. Called by :func:`birn.lab.fit`."""
    if not jax.config.read("jax_enable_x64"):
        raise LabError(
            'training needs float64: call jax.config.update("jax_enable_x64", True) right after '
            "importing jax"
        )
    slots = _slots(spec)
    if not slots:
        raise LabError(
            "training needs parameters to fit: list them in the 'trainable' field of the graph, "
            'e.g. {"path": "nodes.slow.params.rate", "transform": "softplus"}'
        )
    scored = [
        np.concatenate([v[m[:, k], k] for v, m in zip(targets.values, targets.masks, strict=True)])
        for k in range(len(targets.names))
    ]
    for name, column in zip(targets.names, scored, strict=True):
        if not column.size:
            raise LabError(f"target {name}: no training row; every mask is false")
    if training.noise is None:
        scale = np.array([float(np.std(column)) or 1.0 for column in scored])
    else:
        noise = np.atleast_1d(np.asarray(training.noise, dtype=float))
        if noise.size not in (1, len(scored)):
            raise LabError(f"Training.noise has {noise.size} values for {len(scored)} targets")
        scale = np.broadcast_to(noise, (len(scored),)).copy()
    data = _prepare(spec, episodes, targets, scale, alpha)
    columns = tuple(tuple(int(i) for i in np.flatnonzero(column)) for column in allowed.T)
    if not head:
        columns = tuple((k,) for k in range(len(scored)))
    problem = _problem(structure_key(spec), slots, columns, head)

    # Optimize from every start and keep the lowest loss.
    runs, vectors = [], []
    for point in _starting_points(spec, training.starts, seed):
        vector, value, steps, converged = problem.solve(
            jnp.asarray(point), data, training.max_steps
        )
        value = float(value)
        usable = math.isfinite(value) and bool(jnp.all(jnp.isfinite(vector)))
        vectors.append(vector)
        status = "converged" if converged else f"stopped after {training.max_steps} steps"
        runs.append(
            {
                "start": _values(slots, data, point),
                "end": _values(slots, data, vector) if usable else None,
                "loss": value if usable else None,
                "steps": int(steps),
                "status": status if usable else "failed: not finite",
            }
        )
    good = [i for i, run in enumerate(runs) if run["loss"] is not None]
    if not good:
        raise LabError("training failed from every start: the loss is not finite")
    # Among equal losses keep the earliest start: the declared one wins when nothing beats it.
    lowest = min(runs[i]["loss"] for i in good)
    tied = lowest * (1.0 + 1e-8) + 1e-14 * sum(column.size for column in scored)
    chosen = next(i for i in good if runs[i]["loss"] <= tied)
    best, best_loss = vectors[chosen], runs[chosen]["loss"]

    notes = []
    if runs[chosen]["status"] != "converged":
        notes.append(f"the best start {runs[chosen]['status']}; raise max_steps or change init")
    failed = len(runs) - len(good)
    if failed:
        notes.append(f"{failed} of {len(runs)} starts failed")

    n_rows = sum(column.size for column in scored)
    n_head = (int(allowed.sum()) + len(scored)) if head else 0
    freedom = n_rows - n_head - len(best)
    estimates = None
    if training.confidence is None:
        notes.append("intervals were not requested")
    elif training.noise is None and freedom < 1:
        notes.append(f"no intervals: {n_rows} rows for {n_head + len(best)} fitted numbers")
    else:
        from scipy.stats import chi2, f

        for _ in range(5):
            if training.noise is None:
                quantile = f.ppf(training.confidence, 1, freedom)
                threshold = float(quantile * best_loss / freedom)
            else:
                threshold = float(chi2.ppf(training.confidence, 1))
            threshold = max(threshold, 1e-14 * max(best_loss, 1e-14))
            try:
                estimates = _intervals(
                    problem, data, best, best_loss, threshold, slots, training.max_steps
                )
                break
            except _Better as found:
                best, value, _, _ = problem.solve(found.vector, data, training.max_steps)
                best_loss = float(value)
                notes.append("the interval search found a better fit than the starts; it was used")
        else:
            notes.append("no intervals: the search kept finding better fits; use more starts")

    usable = [runs[i]["loss"] for i in good]
    agree = sum(loss <= best_loss * (1.0 + 1e-4) + 1e-12 * n_rows for loss in usable)
    if agree < len(usable):
        notes.append(
            f"{len(usable) - agree} of {len(usable)} starts ended in a worse fit: the loss has "
            "several local optima, which can mean that the graph does not match the process"
        )
    fitted = _with_values(spec, slots, data, best)
    for entry in fitted.resolved()["trainable"]:
        if entry["transform"] == "bounded":
            (bottom, top), value = entry["bounds"], entry["init"]
            for side, bound in (("lower", bottom), ("upper", top)):
                if abs(value - bound) < 1e-3 * (top - bottom):
                    notes.append(
                        f"{entry['path']} ended at its {side} bound {bound:g}; a better value may "
                        "lie outside"
                    )
    final, first = _values(slots, data, best), _values(slots, data, _starting_points(spec, 1, 0)[0])
    if estimates is None:
        labels = [s.path if s.scalar else f"{s.path}[{i}]" for s in slots for i in range(s.size)]
        empty = {"low": None, "high": None, "status": "interval not computed"}
        transforms = [s.transform for s in slots for _ in range(s.size)]
        estimates = [
            {"path": p, "transform": t} | empty for p, t in zip(labels, transforms, strict=True)
        ]
    for record, value, start in zip(estimates, final, first, strict=True):
        record |= {"start": start, "value": value}
    report = {
        "optimizer": f"Levenberg-Marquardt, optimistix {optx.__version__}, tolerance {TOLERANCE:g}",
        "max_steps": training.max_steps,
        "confidence": training.confidence,
        "noise": None if training.noise is None else scale.tolist(),
        "residual_scale": scale.tolist(),
        "loss": best_loss,
        "starts": runs,
        "starts_in_agreement": agree,
        "estimates": estimates,
        "initial_spec_sha256": spec.hash,
        "notes": list(dict.fromkeys(notes)),
    }
    return fitted, report


def _values(slots, data, vector) -> list[float]:
    """Parameter values, one number per component, kept strictly inside their domain."""
    vector, values = np.asarray(vector, dtype=float), []
    for slot in slots:
        part = vector[slot.start : slot.start + slot.size]
        low, high = float(data["low"][slot.start]), float(data["high"][slot.start])
        value = np.asarray(_to_value(slot.transform, jnp.asarray(part), low, high))
        if slot.transform == "softplus":
            value = np.clip(value, 1e-12, 1e12)
        elif slot.transform == "bounded":
            margin = 1e-9 * (high - low)
            value = np.clip(value, low + margin, high - margin)
        values += [float(v) for v in value]
    return values


def _with_values(spec: Spec, slots, data, vector) -> Spec:
    """A new graph with the fitted values, which also become the new starting values."""
    values, mapping = _values(slots, data, vector), spec.resolved()
    for entry, slot in zip(mapping["trainable"], slots, strict=True):
        part = values[slot.start : slot.start + slot.size]
        if slot.transform == "softmax":  # remove round-off so that the weights add up to one
            part = (np.array(part) / np.sum(part)).tolist()
        value = part[0] if slot.scalar else part
        mapping["nodes"][slot.node]["params"][slot.key] = value
        entry["init"] = value
    return Spec(mapping)


def describe_estimate(record: dict[str, Any], confidence: float | None) -> str:
    """One readable line: the value, its interval and a warning when the data do not fix it."""
    text = f"{record['path']}: {record['start']:.4g} -> {record['value']:.4g}"
    low, high, status = record["low"], record["high"], record["status"]
    level = f"{confidence:.0%}" if confidence else ""
    if status == "determined":
        return f"{text}, {level} interval {low:.4g} to {high:.4g}"
    if status == "lower limit only":
        return f"{text}, NOT FIXED BY THE DATA: {low:.4g} or more fits equally well ({level})"
    if status == "upper limit only":
        return f"{text}, NOT FIXED BY THE DATA: {high:.4g} or less fits equally well ({level})"
    if status == "not determined":
        return f"{text}, NOT FIXED BY THE DATA: every value tried fits equally well"
    return f"{text} ({status})"
