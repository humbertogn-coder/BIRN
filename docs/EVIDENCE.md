# Evidence

What the comparisons in this repository showed. Read across a row, never down a column: tasks, data and
metrics differ, so the scores cannot be ranked together.

| Label | Meaning |
|---|---|
| reported | Run here under a protocol frozen first. Its record and code are in the repository. Not rerun for this release. |
| reproduced | Rerun for this release with the same result. |
| exploratory | No frozen protocol or too little replication for a conclusion. |
| unavailable | Mentioned in the project, but the material was never received. |

Nobody outside the project has reproduced any result.

## Numerical validity

| Question | Evidence | Label |
|---|---|---|
| Do the equations give the analytical answers? | `docs/VALIDATION.md` | reproduced, 2027-01-01 |
| Do the comparison tools recover a known answer? | `library-pulse-v1`: exact controls within 1e-16, delayed inputs exact on the delay, matching tanks exact on the mixture | reproduced, 2027-01-01 |
| Do the intervals of trained parameters keep their promise? | 94 to 95 % coverage in 1000 simulated repeats, nominal 95 % | reproduced, 2027-01-01 |
| Do trained tank rates help on synthetic data? | `library-trained-v2`, `800c4e1`: 27 to 30 % better than a wrong guess when the process is two tanks, equal to eight fixed tanks; six times the error of delayed inputs on a pure delay | reported, 3 data sets |

## Predictive studies

| Question | Protocol, freeze, source | Data and split | Result (test) | Uncertainty | Reading | Label |
|---|---|---|---|---|---|---|
| Is a trained compartment network a good general learner? | `phase3c-fair-v1`, `27d7177`, `docs/STATUS.md` | Friedman #1 and NARMA-10, held-out samples | R² 0.952 vs Neural ODE 0.950, MLP 0.943. NRMSE 0.422 (best BIRN) vs GRU-16 0.036 | SD of 3 seeds | Level on one saturated task, over ten times worse on the other | reported |
| Do trained residence times remove dispersion? | `phase5a-trainable-pfr-v1`, `b9c5f45`, `docs/EXPLORATION.md` §1b | delay-10 | NRMSE 0.664 trained vs 0.611 fixed vs GRU-16 0.002 | SD of 3 seeds | No. The fixed line used a smaller penalty | reported |
| Do reactions beat explicit products? | `plant-phase3-hybrid-v1`, `26b0508`, `docs/PLANT_RESULTS.md` | delayed product | NRMSE 0.0053 in 132 s vs 0.0051 in 7 s; regression on lag products 2.7e-5 | SD of 5 seeds | No. Timings belong to that setup | reported |
| Does a mechanism-based model forecast real cells better? | `phase4b-sakuu-forecast-v1`, `5d201b3`, `docs/STATUS.md` | 23 public Li-metal cells, whole cells held out | no difference from the best baseline in 8 settings | bootstrap over cells | Not supported | reported |
| Do known rate laws help with little ageing data? | `aging-physics-v1`, `a03380a`, `docs/AGING_RESULTS.md` | synthetic cells | 0.27 pp with 10 cells when the laws are known; learned laws meet one of four criteria | 5 seeds | Correct physics helps; the learned version only partly | reported |
| Do chemical layers help neural networks? | `hybrid-v1`, `8388bff`, `docs/HYBRID_RESULTS.md` | 13 synthetic problems | better in 3, worse in 8 | 5 seeds | Not supported | reported |
| Do physics–ML hybrids forecast a simulated fleet better? | `forecast-v1`, `03c15cf`; `forecast-v2`, `379f6cd`; `docs/FORECAST_V2_RESULTS.md` | PyBaMM cells; v2 on 80 fresh ones | RMSE 0.132 % for a hybrid and GRU ensemble vs 0.161 % best single; 0.141 % for hybrids alone (difference not significant) | bootstrap over cells | The gain comes from hybrids and ensembling, not from reactor blocks. Rare collapses dominate out of range | reported |
| Do adaptive transport networks remember better? | `physarum-v1`, `4ce1f01`, `docs/PHYSARUM_RESULTS.md` | in-context association | MSE 0.453 vs 0.162 for fast weights | 3 seeds | Not supported. The mechanism is a constrained fast weight | reported |
| Can such a network repair itself? | `self-repair-v1`, `63a705f`, `docs/SELF_REPAIR_RESULTS.md` | removed nodes | redistribution +1.6 points [1.0, 2.1]; replacement with the lost parameters +12.1, and +9.4 [8.1, 10.7] in ten new seeds | bootstrap, 3 seeds | Autonomous repair not supported. Replacement uses extra information | reported |
| Do reactor states predict measured voltage better? | `electrochem-v1`, `6c7fbb2`, `docs/ELECTROCHEM_RESULTS.md` | 6 held-out NMC811 cells | MAE 20.4 mV vs matched control 21.9, spline 18.6, GRU 16.2 | bootstrap over 6 cells; matched differences include 0 | No demonstrated advantage. One discharge rate; kinetic constants not identifiable | reported |
| Which reactor families keep a signal? | `docs/EXPLORATION.md` §1 | synthetic | tanks in series keep short delays best among the reactors tried | 3 seeds, one setting each | Screening only | exploratory |
| Memory-lesion pilot | not in the repository | | | | No statement is possible | unavailable |

## What may be said

- The library computes its defined operations within the stated tolerances.
- In these experiments conventional models often matched or exceeded reactor-based predictors.
- Correct physical knowledge helped when it stated the right quantity, for example a charge inventory or
  a known rate law.

## What may not be said

That reactor networks predict better in general, learn biologically, discover mechanisms, or are new.
The literature matrix (`docs/LITERATURE.md`) is mostly second-hand and has not been checked at source.

The raw data of the two measured studies are not distributed. Redistribution rights of the NMC811 and
Li–S files are unverified.
