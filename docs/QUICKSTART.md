# Quickstart

Ten minutes, CPU only, offline after the installation. The Python blocks on this page run in order and
are executed by the test suite.

## 1. Install

Anaconda Prompt, from the repository root:

```bat
conda env create -n birn-library -f environment.yml
conda activate birn-library
python -m pip install -e ".[dev]"
python -c "import birn; print(birn.__file__, birn.__version__)"
```

Use another name after `-n` if `birn-library` exists.

## 2. Run a pulse

```python
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
from birn import lab

spec = lab.example("two_tanks")
print(spec.describe())
run = lab.run(spec, inputs={"pulse": [1.0, 1.0, 0.0, 0.0]}, dt=1.0)
np.testing.assert_allclose(run.outputs["memory"][-1], [0.1170196443, 0.2386512185], atol=1e-9)
```

Input row `j` is held during interval `j`. Output row `j` is the value at the **end** of that interval.

## 3. Change one parameter

```python
edited = spec.replace("nodes.slow.params.rate", 1.0)
again = lab.run(edited, inputs={"pulse": [1.0, 1.0, 0.0, 0.0]}, dt=1.0)
assert np.array_equal(again.outputs["memory"][:, 0], again.outputs["memory"][:, 1])
assert spec == lab.example("two_tanks")  # the original did not change
```

## 4. Change the structure

Edit a dictionary and validate it:

```python
mapping = spec.to_dict()
mapping["nodes"]["slow"] = {"kind": "cascade", "params": {"stages": 4, "tau": 4.0}}
cascade = lab.from_dict(mapping)
pulse = {"pulse": [1.0, 1.0] + [0.0] * 14}
for graph in (spec, cascade):
    print(lab.run(graph, inputs=pulse, dt=1.0).outputs["memory"][:, 1].round(3))
```

The single tank answers at once and fades. The cascade answers later, with a hump. Both hold the
signal for 4 time units on average.

## 5. Move real matter

```python
exchange = lab.example("exchange_pair")  # 1 mol/L in 1 L, connected to an empty vessel of 2 L
physical = lab.run(exchange, ts=[0.0, 1.0, 5.0, 60.0])
print(physical.summary())
np.testing.assert_allclose(physical.outputs["A_pair"][-1], 1 / 3, atol=1e-6)
```

The summary reports the moles in each vessel and the error of the balance. Row 0 is the initial state.

## 6. Fit two targets and keep the model

```python
import tempfile

data = lab.dataset("pulse_memory", seed=17)
model = lab.fit(spec, train=data.train, validation=data.validation, alpha=1e-3)
predictions = model.predict(data.test.inputs)
print(lab.evaluate(predictions, data.test.targets, ["mae", "rmse"]).summary())

folder = model.export(tempfile.mkdtemp() + "/pulse_fit")
reloaded = lab.load_model(folder).predict(data.test.inputs)
assert all(map(np.array_equal, reloaded.values, predictions.values))
```

## 7. Estimate a residence time

Simulated readings of a tank with rate 0.25, and a graph that starts from a wrong guess:

```python
pulse = np.tile([1.0] * 4 + [0.0] * 4, 6)
truth = spec.replace("outputs", {"reading": ["slow.out"]})
reading = lab.run(truth, inputs={"pulse": pulse}, dt=1.0).outputs["reading"]
reading = reading + 0.02 * np.random.default_rng(0).standard_normal(reading.shape)
observed = lab.Split.from_arrays([{"pulse": pulse}], [reading], target_names=["reading"])

guess = truth.replace("nodes.slow.params.rate", 1.0).replace(
    "trainable", [{"path": "nodes.slow.params.rate", "transform": "softplus"}]
)
fitted = lab.fit(guess, train=observed, method="none", training=lab.Training())
print(fitted.summary())
rate = fitted.estimates[0]
assert rate["status"] == "determined" and rate["low"] < 0.25 < rate["high"]
```

Read the interval before the value. When the data cannot fix a parameter, the summary says so.

## 8. Next

Run the lessons, `python examples/library/01_pulse.py` to `08_train_dynamics.py`. Add `--out results` to
save tables and exports. Then read [Architectures](ARCHITECTURES.md) to build your own graph.
