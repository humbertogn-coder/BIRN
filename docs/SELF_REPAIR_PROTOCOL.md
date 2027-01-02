# self-repair-v1 — protocol

_Frozen 2026-12-30 before generating any test episode of this experiment. Configuration
`configs/recovery/self_repair_v1.json`; code `src/birn/recovery`, `benchmarks/recovery`;
decision D-0053. Mathematics: `docs/SELF_REPAIR_MATHEMATICS.md`._

## 1. Question

Can the Physarum Hill network (`P2_x`, frozen physarum-v1 checkpoints) recover stored
associations after permanent loss of compartments, through its own local dynamics, and better
than conventional networks with equivalent damage?

## 2. Material

- `BIRN_Memory_Lesions.zip` **was not supplied**. Its table was reproduced independently from
  the three stored checkpoints, on validation episodes (60 masks or all of them):

  | Nodes removed | Removed: reported / reproduced | Mean-replaced: reported / reproduced |
  |---|---|---|
  | 0 | 93.35 / 93.63 | |
  | 1 | 80.31 / 80.61 | 91.13 / 91.47 |
  | 2 | 70.61 / 70.64 | 88.31 / 88.81 |
  | 3 | 64.04 / 64.21 | 84.38 / 85.23 |
  | 5 | 57.03 / 56.62 | 74.21 / 74.77 |

- Task: four key -> +-1 associations, 20 blank steps, damage, autonomous recovery (blank
  input), four queries. Validation and calibration use training keys; tests use the disjoint
  test keys with new episode seeds.
- A removed unit is masked before and after every step; tests prove that arbitrary values in
  removed states change nothing afterwards. Queries run on a copy of the state for each
  recovery time.

## 3. Interventions

`R0` original dynamics; `R1` homeostatic capacity; `R2` flux-allocated budget; `uniform`
global rescaling; `R5` compartment replacement: the node restarts with the mean surviving
conductance of each neighbour and its local equilibrium state, **reusing its trained static
parameters**; `R5_static` restarts conductances at their trained initial value;
`R5_new_random` / `R5_spare` have lost the static parameters too (redrawn / averaged from
survivors); `R6` = R2 + R5; `mean`, `random`, `zero`, `neighbor`: standard replacements.
In every case the output head survives. Conventional models get the same treatments:
removal, restart of lost states at static initial values, mean, random.
Mechanisms start at the damage time.

## 4. Validation record (P2_x, 20 % removal; accuracy %, mean of 3 seeds)

| Arm | t = 0 | t = 10 | intact, t = 10 |
|---|---|---|---|
| R0 | 70.7 | 72.7 | 91.0 |
| R1, gamma 0.01 / 0.03 / 0.1 / 0.3 / 1 | 70.7 ... 67.4 | 72.4 / 71.9 / 70.2 / 65.8 / 61.1 | 91.0 ... 83.9 |
| R2 fixed budget, rho 0.03, p 2 | 70.9 | 74.6 | 89.9 |
| R2 fixed budget, rho 0.1, p 2 | 71.3 | 74.9 | 85.0 (excluded: degradation) |
| uniform | 69.7 | 71.2 | 91.0 |
| R5 (`local`) | **87.0** | **85.6** | 91.0 |
| R5_static | 80.5 | 79.6 | 91.0 |
| mean replacement | 88.3 | 85.5 | 91.0 |

Frozen by rule (best validation accuracy at t = 10 with at most 2 points of intact
degradation): R2 fixed budget, rho = 0.03, p = 2; R5 equilibrium / local. R1 never helped; its
least harmful nonzero strength (0.01) is tested once.

**Concern recorded before the test.** R5 already gives its full gain at t = 0. That is the
signature of *substitution* (plausible values replacing missing ones), not of recovery
unfolding in the dynamics. Accuracy rising above the immediate post-repair value is therefore
judged separately (criterion 6).

## 5. Primary comparisons and criteria

Condition: `P2_x`, 2 of 10 nodes removed, 10 recovery steps, 1024 episodes, 20 masks, 3 seeds.
Endpoint: sign accuracy minus that of time-matched `R0`. Two primaries, because they answer different
questions: **PR (redistribution) = R2**; **PC (compartment replacement) = R5**. "Promising":

1. at least +5 points; 2. positive in all three seeds; 3. intact accuracy at most 2 points
lower; 4. less than 50 % additional inference time; 5. no access to deleted information
(tests). Reported in addition: 6. does accuracy rise with recovery time, beyond R0's own drift?

"Stronger": also exceeds mean replacement, and the damaged-and-restarted conventional models at
matched state loss, including damage-aware training. Thresholds are pilot decisions.

Uncertainty: hierarchical bootstrap (seeds, then masks, then episodes; 4000 resamples).

## 6. Order of execution and budget

60 CPU-minutes over all processes, counted by `benchmarks/recovery/budget.py` (11.2 used at the
freeze). Order: C and cost; B, targeted; D; E; A; then R3 topologies (ring, random, modular;
small world exists), R4 and F (node-dropout and restart training for `P2_x`; node dropout for
the conventional models). If a primary meets criteria 1-5, a confirmation with 10 new training
seeds of `P2_x` has priority over R3 and F when both do not fit. R4 selects its threshold on
validation. Planned omissions: edge-dropout and structured-damage training, learned spare compartments.

## 7. Definitions

Units: Physarum node; Hebbian unit (row and column); GRU / LSTM coordinate; fwp key column or
value row. 20 % of units is rounded, at least 1. All comparisons between families also report the
fraction of dynamic states removed. Eigenvector centrality is computed on mean conductances,
since the structural centrality of a complete graph is uniform.
Forgetting curves: lead-in padding `max(0, 20 - delay)`, as in training; delays above 20 extrapolate.
