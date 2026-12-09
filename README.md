# BIRN — Bio-Inspired Reactor Networks

Differentiable compartmental chemical reaction networks for scientific machine learning and
dynamical systems. **Private research prototype (pre-alpha).** Nothing here demonstrates
that the method works; see `docs/STATUS.md` for what has actually been implemented and
measured.

## Status

Phase 3 completed (2026-12-08). Implemented and tested on CPU/float64:

- reaction networks with integer stoichiometry, catalysts and conservation laws
- elementary mass-action kinetics with positive parameterization
- batch reactors, constant-volume CSTRs and networks of compartments with passive
  (membrane) and directed transport, unequal volumes, open-system accounting
- fixed-step RK4 and Diffrax adaptive solvers, differentiable end to end with `jax.grad`
- trainable static and sequence reactor models, training loop, synthetic tasks and
  baselines (`birn.network`, `birn.training`, `birn.tasks`, `birn.baselines`)

Results so far (`docs/STATUS.md`): BIRN learns nonlinear maps (XOR 0.825 accuracy; its
linear-motif ablation stays at chance) but is clearly weaker and much slower to train than
MLP/GRU/Neural ODE baselines. Phase 3 found no advantage of compartmental structure over an
unstructured reaction network of equal size, an input bottleneck, and that a fixed random
chemical reservoir with a closed-form readout beats gradient-trained BIRN on NARMA-10.

Not implemented yet: estimator-style API, hybrid readout training, battery data. See
`docs/ROADMAP.md`.

## Example

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import birn
from birn import motifs, topology

network = birn.CompartmentNetwork(
    motifs.memory_motif(), n_compartments=3, volumes=[1.0, 2.0, 0.5],
    passive_edges=topology.ring(3),
)
params = birn.NetworkParameters(
    rate_constants=jnp.array([2.0, 1.0, 0.2, 0.1, 3.0, 0.5]),
    passive_conductance=0.3,
)
c0 = jnp.zeros((3, 4)).at[0, 0].set(1.0)
traj = birn.simulate(network, params, c0, jnp.linspace(0.0, 10.0, 101))
print(birn.conservation_residual(traj, jnp.ones(4)))  # round-off level
```

Reference checks (analytic errors, convergence, conservation, gradients):

```bash
python examples/phase1_reference_checks.py   # writes artifacts/phase1/
```

## Install (CPU)

Windows, Anaconda Prompt, from the repository root:

```bat
conda env create -f environment.yml
conda activate birn
python -m pip install -e ".[dev]"
python -m pytest -q
```

Python >= 3.12 is required (JAX 0.12). See `docs/DECISIONS.md` D-0003.

## Documentation

- `docs/PROJECT_MASTER.md` — scientific and engineering specification (internal)
- `docs/STATUS.md` — current state, measured results, open risks
- `docs/MATHEMATICS.md` — equations as implemented, sign conventions, invariants
- `docs/ROADMAP.md` — phases and acceptance gates
- `docs/DECISIONS.md` — decision log
- `docs/LITERATURE.md` — prior-art matrix (unverified skeleton)
- `AGENTS.md` — instructions for AI coding agents

## Licence and citation

Not yet decided. All rights reserved until the researchers approve a licence.
