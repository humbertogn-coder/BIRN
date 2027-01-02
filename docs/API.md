# API of `birn.lab`

Everything below is importable from `birn.lab`. The lower-level functional API of `birn` and
`birn.plant` is unchanged. Arguments after `*` are keyword-only. All results are NumPy arrays.

## Graphs

| Call | Returns | Raises |
|---|---|---|
| `examples()` | names of bundled graphs | |
| `example(name)` | `Spec` | `LabError`, `SpecError` for `invalid_*` |
| `example_mapping(name)` | raw dictionary, not validated | `LabError` |
| `from_dict(mapping)` | `Spec` | `SpecError` |
| `load(path)` | `Spec`; duplicate keys and NaN are refused | `SpecError`, `OSError` |
| `validate(mapping)` | `ValidationReport(ok, issues)`, `.summary()` | |
| `catalogue()` | one record per unit type | |

`Spec` is immutable and hashable.

| Member | Meaning |
|---|---|
| `mode`, `hash` | `"signal"` or `"physical"`; SHA-256 of the resolved graph |
| `to_dict()`, `resolved()` | copy as written; copy with defaults filled in |
| `replace(path, value)` | new `Spec` with one existing field changed |
| `save(path, *, overwrite=False)` | writes JSON |
| `describe()`, `to_mermaid()`, `notes()` | text, drawing as text, structural warnings |
| `ordering()`, `output_columns(name)`, `state_size()` | axis labels and sizes |

`SpecError.issues` is a tuple of `Issue(path, value, expected, fix)`.

## Running

`run(spec, inputs=None, *, dt=None, ts=None, solver=None) -> RunResult`

| Mode | Arguments |
|---|---|
| signal | `inputs`: name to `(T,)` or `(T, width)`. `dt`: positive scalar or `(T,)` |
| physical | `ts`: increasing times, the first one holds the initial state. `solver`: `birn.SolverConfig` |

Default solver: `tsit5` with `rtol=1e-8, atol=1e-10` in float64 and `1e-5, 1e-7` in float32.

| `RunResult` | Signal | Physical |
|---|---|---|
| `status` | `"ok"` or `"failed"` | same |
| `time` | `(T,)`, interval ends | `(T+1,)`, equal to `ts` |
| `outputs[name]` | `(T, columns)` | `(T+1, columns)`, mol/L |
| `states` | one `(T, states)` array per node with memory | `amounts` and `concentrations`, `(T+1, N, S)` |
| `diagnostics` | `state_ranges`, `warnings`, `failure` | `solver_steps`, `min_concentration`, `balance_residual`, `invariant_drift`, `inventory`, `warnings`, `failure` |
| `columns`, `config`, `manifest`, `spec` | labels, resolved settings, provenance, graph | same |

`summary()` returns text. `export(path, *, overwrite=False)` writes `config.json`, `manifest.json`,
`summary.json`, `outputs.csv`, `states.npz` and `architecture.mmd`. Inputs are identified by a hash and
not written as such. Outputs and states may still reveal them: a delay stores past samples, and an
output may list an input. Check before sharing an export made from private data.

`run_batch({name: spec_or_mapping}, **run_arguments) -> BatchResult` has `rows`, `results` and
`summary()`. Invalid and failed cases keep a row.

## Learning

| Call | Notes |
|---|---|
| `dataset("pulse_memory", *, seed=17)` | `Dataset` with `train`, `validation`, `test`, `metadata` |
| `Episode(id, inputs, dt=1.0)` | one unlabelled sequence, for `predict` on new data |
| `Split.from_arrays(inputs, targets, *, target_names, dt=1.0, ids=None, masks=None, units=None)` | your data: one entry per episode, targets `(T, p)`, boolean masks |
| `Dataset(name, train, validation, test, metadata={})` | refuses an episode in two splits |
| `fit(spec, *, train, validation=None, method="ridge", alpha=1e-3, seed=None, select=None, training=None)` | `FittedModel`; `spec` is never modified |
| `model.predict(inputs)` | takes `split.inputs`, which holds no labels |
| `evaluate(predictions, targets, metrics=("mae", "rmse"))` | `Evaluation`: `rows`, `episodes`, `value(metric, target)`, `summary()` |
| `compare(cases, *, data, seeds=(None,), metrics=("mae", "rmse"))` | `Comparison`: `rows`, `episodes`, `summary(split)`, `paired(...)`, `export(path)` |
| `model.export(path, *, predictions=None, targets=None, overwrite=False)` | folder for `load_model` |
| `load_model(path)` | checks schema, hashes and shapes |

`method`: `"ridge"` (linear head), `"none"` (the outputs are the predictions) or `"mean"` (`spec=None`).
`alpha` may be a list: the lowest mean validation RMSE wins and ties go to the smaller value. `select`
restricts a target to some named outputs, `{"delayed": ["taps"]}`. Metrics: `mae`, `rmse`, `nrmse` (RMSE
over the population standard deviation of the scored target; `None` when it is constant).

`Case(spec, method="ridge", alpha=1e-3, select=None, training=None)` configures one row of a comparison.

### Training graph parameters

`Training(starts=20, max_steps=100, confidence=0.95, noise=None)` makes `fit` adjust the `trainable` entries of a
signal graph, together with the readout. It needs float64.

| Field | Meaning |
|---|---|
| `starts` | starting points; the first is `init`, the others are drawn around it with `seed` |
| `max_steps` | Levenberg-Marquardt steps per start |
| `confidence` | level of the intervals; `None` skips them |
| `noise` | known standard deviation of the targets, one number or one per target. Otherwise it is estimated from the residuals |

The fitted graph is `model.spec`. `model.estimates` has one record per number:

| Key | Meaning |
|---|---|
| `path`, `transform`, `start`, `value` | which parameter, first starting value, fitted value |
| `low`, `high` | limits of the interval; `None` when there is no limit within a factor 10⁴ (or within the bounds) |
| `status` | `determined`, `lower limit only`, `upper limit only`, `not determined`, `interval not computed` |

`model.report["training"]` keeps every start with its end point, loss, steps and outcome. Notes announce
local optima, starts that failed, values that ended at a bound and searches that ran out of steps.

## Errors

| Class | `code` | When |
|---|---|---|
| `LabError` (a `ValueError`) | `error` | wrong arguments, damaged files |
| `SpecError` | `invalid_spec` | the graph is not valid; lists every problem |
| `DomainError` | `out_of_domain` | a unit received a value outside its domain |

Exports raise `FileExistsError` instead of replacing results. A solver that gives up does not raise:
`status` is `"failed"`.

## For developers

`birn.lab.signal.compile_signal(spec)` returns a jitted, differentiable function with its parameter
pytree. `birn.lab.physical.to_network(spec)` returns the arguments of `birn.simulate`.
