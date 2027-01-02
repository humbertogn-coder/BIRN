# self-repair-v1 — limitations

- **R5 is not full structural loss.** It assumes that the trained input weights, leak and edge
  parameters of the failed compartment are kept somewhere, and that the readout survives. Without
  them the effect reverses (-5.4 points). It models a compartment that lost its *state*.
- The damage time is known to the mechanism; damage detection was not modelled.
- `BIRN_Memory_Lesions.zip` was not received. Its table was reproduced from the checkpoints with
  differences below 1 point, but its code was not inspected.
- Units are not equivalent between families. State-matched curves reduce the problem but do not
  remove it: a GRU of 7 units loses 14 % at the least, a Physarum node costs 18 % of states.
- Family comparisons are not paired by mask. Three seeds in screening, ten only for the primary
  condition. Three-seed bootstrap intervals are optimistic.
- Decoders are fitted per mask with 4096 offline episodes: they show that information exists,
  not that a network could use it. For Hebbian and intact fwp the linear decoder is below the readout,
  so its values are lower bounds.
- Not run, for budget: ring and random topologies, edge-dropout and structured-damage training,
  second-order combinations, a trained spare compartment, the complete old test suite (43 tests of the
  Physarum and recovery modules pass; no source file outside `birn.recovery` changed).
- The CPU ledger covers every experiment, training, figure and test. A few seconds of interactive
  table printing, lint and formatting were not counted.
- One synthetic task, small networks, no literature review: no novelty is claimed. Biological words are
  names for equations.
