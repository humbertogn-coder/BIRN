# physarum-v1 — protocol of the first execution (screening)

_Frozen 2026-12-30 before any test episode was generated. Configuration
`configs/physarum/physarum_v1.json`; runner `benchmarks/physarum/run.py`; decision D-0051.
Mathematics: `docs/PHYSARUM_MATHEMATICS.md`. Literature: `docs/PHYSARUM_LITERATURE.md`._

## 1. Question and scope

Does a transport network whose conductances adapt to the flux store usable information in its
structure, and is that better than conventional dynamic-weight and recurrent models of matched
size? Scope is section 17 of Carlos's specification (2026-12-30): fixed transport, adaptive
conductance, numerical validation, state-reset interventions, associative memory and switching
environments, against GRU, fixed transport and plasticity controls. Not included: temporal
recall, hysteresis, damage, evolving topology, encoders, electrochemistry.

## 2. Tasks (generators unrelated to transport; `birn.physarum.tasks`)

- **Association (benchmark B).** Four random keys in {-1,+1}^8, each with a random +-1 value,
  are shown once (one step each); after a blank delay each key is shown alone and the model
  returns its value. Training delays 0-20. Training and test keys are **disjoint** pools
  (192 / 64 of the 256 patterns). Test delays 5, 20, and 50, 100 (longer than trained).
- **Switching (benchmark C).** Online linear regression `y_t = w.a_t + noise`; `w` (unit
  vector in R^3) jumps twice at random times in 60 steps. The input is `(a_t, a_{t-1}, y_{t-1})`,
  so the evidence of a switch reaches every model one step later. Metric NRMSE.

Each episode has a new relation, so frozen global parameters cannot contain the answer.
Reference levels: association MSE 1 = no information, 0.75 = remembering only the mean of the
four values; switching NRMSE 1 = zero prediction, and recursive least squares with forgetting.

## 3. Models (same head, optimizer, batches and steps)

Primary Physarum model: **`P2_linear`** (complete graph, 10 nodes, 45 edges, trained
per-edge gain and decay, `F(J) = |J|`), the best flux-driven variant on development data in
both tasks. Other variants are ablations.

| Model | Core parameters (assoc / switch) | Node + edge states | Role |
|---|---|---|---|
| `P2_linear` | 310 / 270 (45 of them unused saturation constants) | 10 + 45 | primary |
| `P2_x`, `P2_xD` | 310 / 270 | 10 + 45 | Hill reinforcement; readout from nodes / nodes and edges |
| `P2_small_world` | 378 / 306 | 18 + 36 | sparse topology |
| `P2_single_rate` | 266 / 226 | 10 + 45 | one decay rate for all edges |
| `P2_hebb_xD` | 310 / 270 | 10 + 45 | signed `x_i x_j` in place of flux magnitude |
| `P1_reservoir` | 310 / 270 (none trained) | 10 + 45 | only the head is trained |
| `P0_fixed` | 175 / 135 | 10 + 0 | fixed conductances |
| `P0_extra_states` | 310 / 270 | 10 + 45 | same edge states, but they do not act on transport |
| `gru_params` | 399 / 315 | 7 | parameter-matched GRU |
| `gru_states` | 11055 / 10395 | 55 | state-matched GRU (35x the parameters) |
| `hebbian` | 183 / 155 | 7 + 49 | differentiable plasticity |
| `fast_weights` | 149 / 121 | 7 + 49 | fast-weight RNN |
| `fwp` | 265 / 169 | 0 + 56 | fast-weight programmer (linear attention with decay) |

The **matched controls** are `gru_params`, `hebbian`, `fast_weights`, `fwp`: no more than 57
dynamic states and 1.3x the parameters. `gru_states` is reported separately.

## 4. Development record (seed 900, development data only)

- Learning rates {0.003, 0.01, 0.03}, extended to 0.1 for the contenders whose best value was
  the edge. Validation MSE of the best rate: association gru_states 0.020, hebbian 0.110,
  **P2_linear 0.139**, fwp 0.152, P2_x 0.213, gru_params 0.215, P2_single_rate 0.221,
  P2_small_world 0.234, P2_xD 0.308, fast_weights 0.389, P0 0.76, P1 0.93; switching
  gru_states 0.224, gru_params 0.381, P2_hebb_xD 0.384, fwp 0.392, hebbian 0.401,
  **P2_linear 0.469**, P2_x 0.576, P2_small_world 0.539, P0 0.73.
- Topology at rate 0.01 with `xD` readout (association / switching): ring of 28 nodes
  0.365 / 0.516, small world 18 0.315 / 0.528, sparse random 14 0.359 / 0.540, complete 10
  0.356 / 0.610. Sparse graphs were not worse, but cost 1.5-3x more time at equal state count.
  The complete graph is used for the ablations because of the time budget.
- **Two controls were repaired before the freeze.** `fast_weights` diverged (vanishing
  variance in the normalisation on blank steps); `hebbian` could not answer a query in the
  same step, which transport can. Repaired, `hebbian` went from 0.755 to 0.110. Leaving it as it
  was would have produced a false Physarum advantage.

## 5. Interventions

After the delay and before the queries: **A** reset nodes, keep conductances; **B** reset
conductances, keep nodes; **C** reset both; **D** keep both. A reset returns a state to its
initial value `x(0)` or `D(0)`. Delays 5, 20, 50. Also: adaptation switched off during inference.
"Retained knowledge" = `(MSE_C - MSE) / (MSE_C - MSE_D)`.

## 6. Hypotheses and rules

Three seeds; 2048 test episodes per condition, identical for all models. Error = mean over
seeds. "Better" = at least **15 % lower MSE (NRMSE for switching)**, a 95 % bootstrap CI over
test episodes of the difference below 0, and the same sign in all three seeds.

| | Hypothesis | Supported if |
|---|---|---|
| **M** | main: advantage over matched controls | `P2_linear` better than the *best* matched control on association (delays 5 and 20 pooled) or on switching |
| **H1** | memory is in the structure | at delay 20, A retains >= 80 % and B retains <= 20 % |
| **H2** | adaptation to unseen relations without gradients | association MSE (5, 20) better than `P0_fixed` and below 0.5, and worse than 0.75 with adaptation switched off |
| **H3** | structure prolongs memory | at delays 50 and 100, better than `P0_extra_states` and below 0.75 |
| **H7** | computational efficiency | inference time per step no more than the best matched control's, with error at most 5 % higher |

**Decision rule.** If M fails on both tasks, no P3-P5 and no electrochemical application of the
generic architecture; the report must say mathematically why. If M holds, a confirmatory
experiment with at least five new seeds follows. H4-H6, H8, H9 are not tested here.

## 7. Limits known in advance

Three seeds; short training (2000 steps); small models; one learning rate per model from one
development seed; episodes share a generator with training (new relations, same
distribution). CPU budget: 41 CPU-minutes were used in development, so with the final runs
the total will slightly exceed the 60 planned.
