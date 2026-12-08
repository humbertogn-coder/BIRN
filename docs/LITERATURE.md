# Literature and prior art

**Status (2026-12-08): unverified skeleton.** The references below are copied exactly from
`docs/PROJECT_MASTER.md` §3.1. They have **not** been checked against the publishers,
DOIs, or code repositories, and no full text has been read, because web access was not
available in the session that created this file (see `docs/DECISIONS.md` D-0007). Do not
cite anything from this file until its row is marked verified.

## Verification table

| ID | Reference (as given in the master spec) | Link(s) | Type per master spec | Verified |
|---|---|---|---|---|
| L01 | Ji and Deng, *Autonomous Discovery of Unknown Reaction Pathways from Data by Chemical Reaction Neural Network*, J. Phys. Chem. A (2021) | https://doi.org/10.1021/acs.jpca.0c09316 | Journal article | No |
| L02 | *Advanced Chemical Computing Using Discrete Turing Patterns in Arrays of Coupled Cells*, Frontiers in Chemistry (2020) | https://doi.org/10.3389/fchem.2020.559650 | Journal article | No |
| L03 | Baltussen et al., *Chemical reservoir computation in a self-organizing reaction network*, Nature 631, 549–555 (2024) | https://doi.org/10.1038/s41586-024-07567-x | Journal article | No |
| L04 | Yirik et al., *ChemReservoir — An Open-Source Framework for Chemically-Inspired Reservoir Computing* (2025) | https://arxiv.org/abs/2506.04249 ; https://github.com/MehmetAzizYirik/ChemReservoir | Preprint + code | No |
| L05 | *Recurrent neural chemical reaction networks that approximate arbitrary dynamics*, Cell Systems (2026) | https://pubmed.ncbi.nlm.nih.gov/42025162/ ; https://arxiv.org/abs/2406.03456 ; https://github.com/alexdack/recurrent_neural_chemical_reaction_networks | Journal article + preprint + code | No |
| L06 | *Recurrent neural chemical reaction networks trained to switch dynamical behaviours through learned bifurcations* (2026) | https://pubmed.ncbi.nlm.nih.gov/42869459/ | Journal article | No |
| L07 | Chen et al., *Neural Ordinary Differential Equations* (2018) | https://arxiv.org/abs/1806.07366 | Conference paper / preprint | No |
| L08 | Hasani et al., *Liquid Time-constant Networks* (2021) | https://arxiv.org/abs/2006.04439 ; https://aaai.org/papers/07657-liquid-time-constant-networks/ | Conference paper | No |
| L09 | Hasani et al., *Closed-form Continuous-time Neural Models* | https://arxiv.org/abs/2106.13898 | Preprint / article | No |
| L10 | Mitchell et al., *Adaptive prediction of environmental changes by microorganisms*, Nature (2009) | https://doi.org/10.1038/nature08112 | Journal article | No |
| L11 | *A heritable iron memory enables decision-making in Escherichia coli*, PNAS (2023) | https://doi.org/10.1073/pnas.2309082120 | Journal article | No |
| L12 | *Multi-Timescale Adaptation and Emergent Learning in Single Bacterial Cells*, PRX Life (2026) | https://doi.org/10.1103/5zbg-8vll | Journal article | No |
| L13 | Stanford/Sakuu lithium-metal cycling dataset article (2025) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12272929/ ; https://doi.org/10.17605/OSF.IO/5DQWG | Data article + dataset | No |
| L14 | Microsoft BatteryML, ICLR 2024 | https://github.com/microsoft/BatteryML | Conference paper + code | No |

## Per-reference analysis template

Fill one block per reference after reading the full text.

```text
ID:
Verified metadata (authors, title, venue, year, DOI) and date checked:
Peer-reviewed or preprint:
Method:
Training target:
Reaction family / kinetics:
Topology / compartments:
Physical (wet) vs simulated implementation:
Code availability and licence:
Benchmarks and metrics:
Limitations stated by authors:
Exact overlap with BIRN:
What BIRN must compare against or reproduce:
```

## Search log

Record every scholarly search so it can be repeated.

| Date | Index | Query | Hits screened | Kept | Notes |
|---|---|---|---|---|---|
| — | — | (no searches run yet) | — | — | — |

## Working conclusion on novelty

Per master spec §3.1: chemical computing and recurrent chemical learning are **not** novel
(e.g. RNCRN and ChemReservoir exist). Whether the specific BIRN combination (trainable
compartmental reaction–transport networks with matched-budget comparisons and CE
forecasting) is novel is an **open question** until the prior-art search is complete.
