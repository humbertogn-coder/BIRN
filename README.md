# BIRN

BIRN is a Python toolkit for asking precise questions about small networks of reactor models. You can
build a network, change one part, run it, check the numbers and compare it with simple controls. It
runs offline on a laptop CPU.

In our own experiments, conventional models often matched or exceeded reactor-based predictors
([evidence](docs/EVIDENCE.md)). Use BIRN to understand how reaction, transport and residence time
shape a response, not because a reactor network is expected to predict better.

**Status:** local release candidate `0.1.0rc2`. Private, not published, no licence yet.

## One question, answered

*Two tanks receive the same short pulse. Which one reacts faster, and which one remembers it longer?*

```python
import jax
jax.config.update("jax_enable_x64", True)  # float64; BIRN never changes this for you

from birn import lab

spec = lab.example("two_tanks")            # residence times 1 and 4
pulse = {"pulse": [1.0, 1.0, 0.0, 0.0]}
run = lab.run(spec, inputs=pulse, dt=1.0)
print(run.summary())
print(run.outputs["memory"].round(3))
```

```text
signal run: ok
4 interval ends, last 4 (dimensionless), float64
output memory, last row: fast.out=0.11702, slow.out=0.238651
[[0.632 0.221]
 [0.865 0.393]
 [0.318 0.306]
 [0.117 0.239]]
```

The fast tank fills more during the pulse. The slow one keeps more at the end. Now give both tanks the
same residence time. The columns must coincide, and the original network stays as it was:

```python
edited = spec.replace("nodes.slow.params.rate", 1.0)
same = lab.run(edited, inputs=pulse, dt=1.0).outputs["memory"]
assert (same[:, 0] == same[:, 1]).all() and edited != spec
```

Mistakes are explained, and a batch keeps the cases that did not work:

```python
batch = lab.run_batch(
    {
        "exchange": lab.example("exchange_pair"),
        "open_tank": lab.example("reacting_cstr"),
        "mistake": lab.example_mapping("invalid_negative_volume"),
    },
    ts=[0.0, 1.0, 5.0],
)
print(batch.summary())
```

```text
3 attempted, 2 successful, 0 failed, 1 invalid
  exchange: ok
  open_tank: ok
  mistake: invalid: nodes.left.volume: got -1.0; expected a finite number > 0.
```

## Install

Python 3.12 or later. From the repository root, in Anaconda Prompt or a shell:

```bat
conda env create -n birn-library -f environment.yml
conda activate birn-library
python -m pip install -e ".[dev]"
python examples/library/01_pulse.py
```

## What it does

| You want to | Use |
|---|---|
| Move and convert matter between well-mixed vessels, with audited balances | physical graphs |
| Study memory: tanks, cascades, delays, saturation, mixing | signal graphs |
| Change a network without touching library code | `spec.replace`, `lab.from_dict`, JSON files |
| Fit a linear readout for several targets on a fixed network | `lab.fit`, `lab.evaluate` |
| Estimate residence times and other graph parameters, with intervals | `lab.fit(..., training=lab.Training())` |
| Compare with delays, the current input and the mean | `lab.compare` |
| Keep a record that can be reloaded | `run.export`, `model.export`, `lab.load_model` |

Eight [lessons](examples/library) take about half a minute in total. Each one has an equation, an independent
check, one thing to change and a note on what it does not show.

## What it does not do

- Estimate rate constants of physical graphs. Training covers signal graphs only.
- Signal feedback loops, time-dependent feeds, changing volumes, temperature, or plug-flow equations.
- Infer mechanisms or predict batteries.

Details: [limitations](docs/LIMITATIONS.md).

## Documentation

[Quickstart](docs/QUICKSTART.md) ·
[Concepts](docs/CONCEPTS.md) ·
[Architectures](docs/ARCHITECTURES.md) ·
[Mathematics](docs/MATHEMATICS.md) ·
[API](docs/API.md) ·
[Validation](docs/VALIDATION.md) ·
[Evidence](docs/EVIDENCE.md) ·
[Extending](docs/EXTENDING.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md) ·
[Contributing](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md) ·
[Research record](docs/RESEARCH_INDEX.md)

## Licence and citation

Not decided. All rights reserved until the maintainer approves a licence.
