# BIRN — Bio-Inspired Reactor Networks

Differentiable compartmental chemical reaction networks for scientific machine learning and
dynamical systems. **Private research prototype (pre-alpha).** Nothing here demonstrates
that the method works; see `docs/STATUS.md` for what has actually been implemented and
measured.

## Status

Phase 3c completed (2026-12-09). Implemented and tested on CPU/float64:

- reaction networks with integer stoichiometry, catalysts and conservation laws
- elementary mass-action kinetics with positive parameterization
- batch reactors, constant-volume CSTRs and networks of compartments with passive
  (membrane) and directed transport, unequal volumes, open-system accounting
- fixed-step RK4 and Diffrax adaptive solvers, differentiable end to end with `jax.grad`
- trainable static and sequence reactor models, training loop, synthetic tasks and
  baselines (`birn.network`, `birn.training`, `birn.tasks`, `birn.baselines`)

Results so far (`docs/STATUS.md`): with standard gradient training BIRN was weak
(Phases 2–3). Training the kinetics by gradient while solving the linear readout in closed
form (variable projection) fixed most of that, but the same procedure improves neural
baselines too. Under identical training (Phase 3c), BIRN matches a Neural ODE and slightly
beats a small MLP on Friedman #1 (all near the noise ceiling), beats a parameter-matched
GRU-4 on NARMA-10, and is more than 10× less accurate than a GRU-16 there. BIRN is a valid
but not superior generic learner; its case rests on physical structure (BIRN-Physics).

First real-data benchmark (23 public lithium-metal cells): a mechanism-structured
BIRN-Physics fade model was not distinguishable from the best simple or neural baseline in
any setting; no model anticipated the capacity knee of an unseen cell design.

Forecasting on a synthetic PyBaMM fleet (`forecast-v1`): hybrid physics–ML models
(universal differential equations) match the best neural forecasters with 149 training cells,
are about a third more accurate with 37 cells and about 13 % more accurate out of range;
nothing anticipates a capacity collapse that is absent from the training data and from the
physics. A follow-up (`forecast-v2`) confirmed on fresh cells that an ensemble of hybrid
models and a GRU forecasts about 18 % better in range than the best single model (mostly
from ensembling), that the hybrids' data efficiency replicates, and that no architecture
helps against the capacity collapses seen out of range.

Not implemented yet: estimator-style API. See `docs/ROADMAP.md`.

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
- `docs/LITERATURE.md` — prior-art matrix (second-hand search results; not yet checked at source)
- `docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md` — specification of the process-network extension
- `docs/PLANT_PROTOCOL.md` — conventions, numerical gates and frozen experiment definitions of that extension
- `docs/PLANT_RESULTS.md` — results of its Phases 2 and 3 (pre-registered outcome: not supported)
- `docs/AGING_PROTOCOL.md` — synthetic ageing study: physics knowledge vs scarce data, extrapolation, mechanisms
- `docs/AGING_RESULTS.md` — its results (correct rate laws help; BIRN-Physics only partly)
- `docs/INTERROGATION_PROTOCOL.md` — batch design of ageing experiments to identify mechanisms on virtual batteries
- `docs/INTERROGATION_RESULTS.md` — its results (large gain with correct models, none under mis-specification)
- `docs/CRITICISM_PROTOCOL.md` — detecting missing ageing mechanisms on PyBaMM virtual batteries
- `docs/CRITICISM_RESULTS.md` — its results (temperature variation within a cell is what detects them)
- `docs/HYBRID_PROTOCOL.md` — chemical-kinetics layers inside conventional neural networks
- `docs/HYBRID_RESULTS.md` — its results (no advantage over rational, polynomial and multiplicative controls)
- `docs/FORECAST_PROTOCOL.md` — forecasting ageing of a PyBaMM fleet with hybrid physics–ML and exotic architectures
- `docs/FORECAST_RESULTS.md` — its results (hybrids win with scarce data and out of range, not with ample data in range)
- `docs/FORECAST_V2_PROTOCOL.md` — improving those forecasts, with confirmation on fresh cells
- `docs/FORECAST_V2_RESULTS.md` — its results (an ensemble of hybrids and a GRU is best in range; no out-of-range gain)
- `docs/PHYSARUM_PROTOCOL.md`, `docs/PHYSARUM_MATHEMATICS.md`, `docs/PHYSARUM_LITERATURE.md` — adaptive transport networks
- `docs/PHYSARUM_RESULTS.md` — results (structural memory is real, no advantage over fast weights)
- `docs/SELF_REPAIR_*.md` — structural damage and recovery (protocol, mathematics, results, limitations, next steps)
- `docs/ELECTROCHEM_*.md` — reactor models on measured Li metal-NMC811 and Li-S cells (protocol, models, results)
- `AGENTS.md` — instructions for AI coding agents

## Licence and citation

Not yet decided. All rights reserved until the researchers approve a licence.
