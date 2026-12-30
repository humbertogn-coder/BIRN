# physarum-v1 — results of the first execution

_Run 2026-12-30 from the frozen commit `4ce1f01` (protocol `docs/PHYSARUM_PROTOCOL.md`, D-0051;
outcome D-0052). 84 final runs, 0 crashed, 3 seeds, 2048 test episodes per condition. Outputs
(Git-ignored): `artifacts/physarum/physarum-v1/` (`summary.json` registered, `posthoc.json`
post hoc)._

## 1. Answer

Conductances that adapt to flux **do** store new information during inference, and that
information sits in the structure, not in the nodes. **They give no advantage**: matched
conventional dynamic-weight models are as good or better at the same state budget and run
about 10 times faster. The mechanism is a constrained form of fast weights / Hebbian memory
(proved and tested, `docs/PHYSARUM_MATHEMATICS.md` §4). No registered hypothesis was supported.

## 2. Registered outcomes (primary model `P2_linear`)

| | Hypothesis | Result | Outcome |
|---|---|---|---|
| **M** | better than the best matched control | association 0.453 vs 0.162 (`fwp`), CI of the difference [+0.285, +0.295]; switching RMSE 0.702 vs 0.633 (`gru_params`), CI [+0.066, +0.071] | **not supported** |
| **H1** | memory in the structure | two seeds retain 100 % with nodes reset and 0-1 % with edges reset; one seed learned nothing | **not supported** as registered |
| **H2** | adapts to unseen relations | association MSE 0.453 vs `P0_fixed` 0.835, but not in every seed | **not supported** as registered |
| **H3** | prolongs memory | delay 50: 0.752 vs 0.818; delay 100: 1.343 vs 1.138 | **not supported** |
| **H7** | computational efficiency | 3.5 vs 0.27 us per step, with higher error | **not supported** |

One of the three `P2_linear` seeds did not train (validation MSE 1.000) at the registered
learning rate of 0.1. That failure drives H1 and H2 and inflates the association error; it
does not decide M (section 4).

## 3. All models (three-seed values)

| Model | States | Parameters (assoc / switch) | Association MSE, delay 20 | Switching NRMSE (mean) | Inference, us/step |
|---|---|---|---|---|---|
| `gru_states` | 55 | 11055 / 10395 | 0.031, 0.036, 0.036 | 0.473 | 0.74 |
| `hebbian` | 56 | 183 / 155 | 0.130, 0.156, 0.358 | 0.634 | 0.24 |
| `fwp` | 56 | 265 / 169 | 0.168, 0.159, 0.146 | 0.631 | 0.27 |
| **`P2_linear`** | 55 | 310 / 270 | 1.000, 0.195, 0.148 | 0.698 | 3.49 |
| `P2_x` | 55 | 310 / 270 | 0.210, 0.210, 0.196 | 0.758 | 3.28 |
| `P2_single_rate` | 55 | 266 / 226 | 0.224, 0.209, 0.219 | 0.757 | 2.95 |
| `P2_small_world` | 54 | 378 / 306 | 0.204, 0.219, 0.261 | 0.728 | 6.89 |
| `P2_xD` | 55 | 310 / 270 | 0.317, 0.250, 0.269 | 0.800 | 2.49 |
| `gru_params` | 7 | 399 / 315 | 0.331, 0.218, 0.209 | 0.630 | 0.14 |
| `fast_weights` | 56 | 149 / 121 | 0.317, 0.265, 0.278 | 0.733 | 0.24 |
| `P0_fixed` | 10 | 175 / 135 | 0.753, 0.751, 1.001 | 0.859 | 0.24 |
| `P0_extra_states` | 55 | 310 / 270 | 0.754, 0.754, 0.753 | 0.641 | 0.32 |
| `P2_hebb_xD` | 55 | 310 / 270 | 0.880, 0.757, 0.758 | 0.638 | 4.21 |
| `P1_reservoir` | 55 | 310 / 270 (untrained) | 0.832, 0.789, 0.829 | 0.797 | 3.06 |

0.75 is what a model gets by remembering only the mean of the four values. The
switching comparisons in sections 2 and 4 use the RMSE; this table divides it by the target
standard deviation (1.00), hence differences in the third decimal. Training on association
took 19-22 s per run for a 10-node Physarum network (33 s for the small world) against 2-10 s for
the conventional models; compilation was 2-5 s for all. Peak process memory was
410-470 MB for every model, that is, dominated by JAX itself.

![accuracy](../artifacts/physarum/physarum-v1/physarum_accuracy.png)
![cost](../artifacts/physarum/physarum-v1/physarum_cost.png)

## 4. Post hoc checks (not registered)

They ask whether the negative result is an artefact of the failed seed or of the protocol.

- **`P2_linear` at learning rate 0.03** trains in all seeds (association 0.219, 0.202, 0.186;
  switching 0.700). `P2_x` was stable from the start. Comparisons at delay 20:

  | | vs `fwp` | vs `hebbian` | vs `gru_params` | vs `fast_weights` |
  |---|---|---|---|---|
  | `P2_x` association (0.206) | **28-30 % worse** (0.158) | equal (0.215) | 19 % better (0.253) | 28 % better (0.287) |
  | `P2_linear`, 0.03 (0.202) | **28 % worse** | equal | 20 % better | 29 % better |
  | `P2_x` switching (0.761) | 20 % worse | 20 % worse | 20 % worse | 3 % worse |
  | `P2_linear`, 0.03, switching (0.700) | 10 % worse | 10 % worse | 11 % worse | 5 % better |

  The advantage over `gru_params` on association reflects 55 states against 7; a 55-state GRU
  reaches 0.034, with 35 times the parameters.
- **Structural memory is real.** For `P2_x`, resetting the nodes after the delay keeps
  99.4-99.9 % of the knowledge and resetting the conductances keeps about 0 % (all seeds).
  The same holds for `hebbian` (82-100 %), `fast_weights` (97-99 %) and `fwp` (100 %): it is a
  property of every dynamic-weight model, not of Physarum. With adaptation switched off at
  inference `P2_x` falls to 1.16-1.62.
- **Retention.** `P2_x` beats the same edge states without transport coupling at delays 50
  (0.457 vs 0.818) and 100 (0.762 vs 1.138), so coupling helps association. But `fwp` stays at
  0.163 and 0.198.
- **Protocol flaw at delay 5.** Training episodes of short delay start with blank steps; the
  delay-5 test did not. With the blanks restored `P2_x` gives 0.206, 0.220, 0.198 instead of
  0.31; `fwp` stays at 0.150-0.172. The ranking does not change; delay 20 was unaffected.
- **Reading does not destroy the memory.** Restoring the state before every query changes the
  error of `P2_x` from 0.208 to 0.204 on average. This was a plausible cause of failure and it is rejected.

![memory](../artifacts/physarum/physarum-v1/physarum_memory.png)

## 5. Ablations

| Question | Finding |
|---|---|
| Fixed vs adaptive | Adaptation is necessary: association 0.75 -> 0.2, switching 0.86 -> 0.70-0.76 |
| Dynamic edges vs equal extra states | Task dependent. Association needs the coupling (0.754 -> 0.206). In switching the coupling **hurts**: 0.644 without, 0.700-0.761 with |
| Flux vs signed (Hebbian) reinforcement in the same network | Flux wins association (0.2 vs 0.76), signed wins switching (0.638 vs 0.70-0.80) |
| Trained vs random internals (P1) | A reservoir is nearly useless here (association 0.79-0.83, switching 0.80) |
| One vs many decay rates | No clear gain from many (0.217 vs 0.206; 0.757 vs 0.758) |
| Linear vs Hill reinforcement | Similar on association; linear better on switching |
| Sparse vs complete graph | Equal within seed spread; about twice the time |

![switching](../artifacts/physarum/physarum-v1/physarum_switching.png)
![conductances](../artifacts/physarum/physarum-v1/physarum_conductances.png)

## 6. Why the mechanism gives no advantage

Established by proof and test:

1. It is a fast-weight network with a symmetric, nonnegative, zero-row-sum matrix, and
   contains Hebbian memory as its weak-adaptation limit. It can match that class; the
   constraints only remove freedom.
2. Conductances see the magnitude of the flux, not its sign, and passive transport cannot
   invert a signal. Signed relations need two edges per coefficient.
3. Neither store is persistent: edges forget at `beta` without flux, nodes at least as fast
   as their leak. "Structure" adds no retention beyond a leaky integrator with that rate.
4. Each step needs a linear solve, `O(N^3)`, where the controls need products, `O(h^2)`.

Consistent with the data, not proved: in switching, what is written depends on the current
conductance (`J = g dx`), so the stored statistic is distorted by what is already stored. This
would explain why the same edges work better when they do not act on transport.

## 7. Limitations

- Three seeds, 2000 steps, small models, learning rates chosen on one development seed.
- Two tasks. Temporal recall, hysteresis, structural damage (H5), data efficiency (H6) and
  the physical applications were not tested.
- The complete graph was used for the ablations, against the preference in the specification.
- 45 of the 310 parameters of `P2_linear` are unused. Its registered learning rate was fragile.
- The two repaired controls (protocol §4) depart from the original papers in one detail each.
- **Budget exceeded:** about 41 CPU-minutes of development, 45 of final runs and 6 of post hoc
  checks, near 92 in total against the 60 requested.
- The literature is unverified (no web access), so nothing here supports a novelty claim.

## 8. Recommendation

By the frozen rule, **stop the generic architecture**: no P3 (encoder), P4 (GRU hybrid) or P5
(evolving topology), and no transfer to the PyBaMM encoder. The obvious repair, signed and
gated writing, turns the network into `fwp`, which already exists and was the best matched model.

What stays open is a different question: systems that *are* flow networks (lithium
connectivity, porous electrodes), where conductance dynamics would be a physical model rather
than a generic learner. If one more cheap test is wanted, H5 (damage and recovery) is the only
untested hypothesis where flow redistribution has a specific physical reason to help.
