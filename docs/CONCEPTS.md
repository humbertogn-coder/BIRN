# Concepts

## Two kinds of graph

| | Physical graph | Signal graph |
|---|---|---|
| A node stores | amounts of species, in mol | a feature, without a unit |
| A connection means | solute crossing between vessels | this value feeds that unit |
| Conserved | every combination `w` with `wᵀS = 0`, apart from feeds | nothing |
| Time axis | the times you ask for, initial state included | the end of each input interval |
| Solved by | an ODE solver | exact updates for held inputs |

A tank in both modes can follow the same first-order curve. The conclusions differ. A physical tank
can support a statement about moles. A signal tank can only support a statement about memory.

## Residence time is memory

A well-mixed vessel with volume `V` and flow `F` renews its content in about `τ = V / F`. Its state is an
average of past inputs with weights that fade as `exp(−t/τ)`. A small `τ` reacts fast and forgets fast.
A large `τ` reacts slowly and remembers longer. No single tank does both, which is why banks use
several.

## Mixing and delaying are different

A tank mixes: inputs from different moments become one number. `N` tanks in series narrow the mixture
(variance `τ²/N`) and do not remove it. A delay line mixes nothing: it stores each sample and returns
it later, at the cost of one stored number per sample. Lesson 4 compares them. BIRN never calls a
finite cascade a plug-flow reactor.

## Reaction adds nonlinearity

Tanks, cascades and delays are linear: twice the input gives twice the output. Products and
saturation need a reaction of order two or higher, `batch_map` in signal mode or mass action in
physical mode. A linear readout on a linear graph is still a linear filter.

## The readout

By default `lab.fit` keeps the graph fixed and solves one ridge regression per target. This asks what is already
present in the stored states. Good performance may come from the states, from the readout or from an
easy task, so every claim needs controls that see the same data: the mean, the current input and
plain delayed inputs.

## What a good fit does not prove

- A fitted rate is not a measured rate. A tank that has settled under a constant input gives the same
  readings for every rate, so no amount of data fixes it. Lesson 7 shows how the input decides what
  can be learned.
- Matching a curve does not identify a mechanism. In lesson 8 two tanks imitate a pure delay: their
  fitted rates agree between data sets and have narrow intervals, and the process contains no tank.
- Training is not always needed. In the same lesson eight fixed tanks predict as well as two trained
  ones. Train when you want the value of a rate, or a small model.
- Compartments with one shared chemistry are equivalent to one larger reaction network
  (`birn.equivalence`). They organize a model and do not enlarge what it can compute.
