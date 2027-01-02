# Literature and prior art

**Status (2026-12-10): two second-hand sources integrated (external search report and the
BIRN-Plant specification); nothing verified against a source by a project member.** Do not
cite anything from this file in a manuscript until its row is marked `Source opened`.

Three levels of evidence are used in this file:

| Level | Meaning |
|---|---|
| `Source opened` | A project member (or an agent with web access, with the date recorded) opened the publisher page, DOI landing page or full text and checked the metadata. |
| `Reported` | An external AI-assisted web search, run by Carlos on 2026-12-10, states that it found and opened the source. Its inline source links were lost when the report was exported (only DOIs and PubMed IDs written in the text survive). Neither Carlos nor a project agent has opened the source. |
| `Memory` | Recalled by an AI agent without any search. Treat as a lead to look up, not as a reference. |

Provenance of the external report: Spanish text supplied by Carlos on 2026-12-10, kept in the
project workspace as `claude/BIRN_busqueda_externa_2026-12-10.md` (not in this repository).
The report states that it used a general web search engine and could open publisher, PubMed,
PMC and repository pages; that it had **no** verifiable access to Google Scholar, Web of
Science, Scopus or Semantic Scholar; and that it could not open the OSF record. Its summary
of BIRN's own numbers comes from our results note and is not independent evidence.

## 1. Master-spec references (L01–L14)

Copied from `docs/PROJECT_MASTER.md` §3.1. The report did not receive this list; it happened
to cover six of the fourteen entries.

| ID | Reference (as given in the master spec) | Link(s) | Evidence level | What was reported or checked |
|---|---|---|---|---|
| L01 | Ji and Deng, *Autonomous Discovery of Unknown Reaction Pathways from Data by Chemical Reaction Neural Network*, J. Phys. Chem. A (2021) | https://doi.org/10.1021/acs.jpca.0c09316 | Reported | Peer-reviewed; DOI matches. Mass action and Arrhenius laws encoded in the architecture; weights are kinetic and stoichiometric parameters; trained by gradient descent on concentration time series; aim is mechanism and parameter inference. Code `DENG-MIT/CRNN`, MIT licence. |
| L02 | *Advanced Chemical Computing Using Discrete Turing Patterns in Arrays of Coupled Cells*, Frontiers in Chemistry (2020) | https://doi.org/10.3389/fchem.2020.559650 | Not checked | — |
| L03 | Baltussen et al., *Chemical reservoir computation in a self-organizing reaction network*, Nature 631, 549–555 (2024) | https://doi.org/10.1038/s41586-024-07567-x | Reported | Peer-reviewed; DOI matches. Formose reaction in a physical CSTR; the chemistry is not trained, only a linear readout on up to 106 ion signals; nonlinear classification, ODE integration and time-series prediction. Code and data on Zenodo; code licence not established. |
| L04 | Yirik et al., *ChemReservoir — An Open-Source Framework for Chemically-Inspired Reservoir Computing* (2025) | https://arxiv.org/abs/2506.04249 ; https://github.com/MehmetAzizYirik/ChemReservoir | Not checked | — |
| L05 | *Recurrent neural chemical reaction networks that approximate arbitrary dynamics*, Cell Systems (2026) | https://pubmed.ncbi.nlm.nih.gov/42025162/ ; https://arxiv.org/abs/2406.03456 ; https://github.com/alexdack/recurrent_neural_chemical_reaction_networks | Reported | Authors Dack, Qureshi, Ouldridge and Plesa; DOI 10.1016/j.cels.2026.101572; PubMed ID matches; peer-reviewed. "Chemical neurons" (fast perceptron species, slow executive species) trained to approximate target dynamics (multistability, oscillations, chaos); DNA strand-displacement implementation discussed. Repository MIT; article CC BY 4.0. No separate physical tanks with trainable volumes, flows or transport were found in the base formulation. |
| L06 | *Recurrent neural chemical reaction networks trained to switch dynamical behaviours through learned bifurcations* (2026) | https://pubmed.ncbi.nlm.nih.gov/42869459/ | Reported | J. R. Soc. Interface (2026), DOI 10.1098/rsif.2026.0169; PubMed ID matches; peer-reviewed. Extends RNCRN to learned bifurcations and training from incomplete vector fields. |
| L07 | Chen et al., *Neural Ordinary Differential Equations* (2018) | https://arxiv.org/abs/1806.07366 | Not checked | — |
| L08 | Hasani et al., *Liquid Time-constant Networks* (2021) | https://arxiv.org/abs/2006.04439 ; https://aaai.org/papers/07657-liquid-time-constant-networks/ | Not checked | — |
| L09 | Hasani et al., *Closed-form Continuous-time Neural Models* | https://arxiv.org/abs/2106.13898 | Not checked | — |
| L10 | Mitchell et al., *Adaptive prediction of environmental changes by microorganisms*, Nature (2009) | https://doi.org/10.1038/nature08112 | Not checked | — |
| L11 | *A heritable iron memory enables decision-making in Escherichia coli*, PNAS (2023) | https://doi.org/10.1073/pnas.2309082120 | Not checked | — |
| L12 | *Multi-Timescale Adaptation and Emergent Learning in Single Bacterial Cells*, PRX Life (2026) | https://doi.org/10.1103/5zbg-8vll | Reported | DOI corresponds to this title. Microfluidic *E. coli* experiments combined with a multi-timescale memory model. Supports the biological metaphor only; it is not evidence about BIRN's performance. |
| L13 | Stanford/Sakuu lithium-metal cycling dataset article (2025) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12272929/ ; https://doi.org/10.17605/OSF.IO/5DQWG | Source opened (article PDF, 2026-12-09); OSF record not opened | Uppaluri et al., Data in Brief 61 (2025) 111787, DOI 10.1016/j.dib.2025.111787, CC BY-NC 4.0: read from the PDF supplied by Carlos (`docs/DATA_AUDIT_SAKUU.md`). The external report agrees on DOI and licence. **Licence of the OSF record itself: still unread.** |
| L14 | Microsoft BatteryML, ICLR 2024 | https://github.com/microsoft/BatteryML | Not checked | — |

## 2. Additional references from the external search (all `Reported`)

Venue and year are given only where the report states them.

### 2.1 Trainable chemical networks and chemical reservoirs

| ID | Reference as reported | Identifier | Relevance to BIRN |
|---|---|---|---|
| R01 | Nagipogu and Reif, *Neural CRNs: A Natural Implementation of Learning in Chemical Reaction Networks*, ACS Synthetic Biology (2025) | DOI 10.1021/acssynbio.5c00099 | Supervised learning implemented as concentration dynamics with uni- and bimolecular reactions; simulation only; code licence not established. High overlap with "learning in a CRN". |
| R02 | Reactive SINDy | DOI 10.1063/1.5066099 | Sparse identification of reaction networks from concentration data; an interpretable comparator. |

### 2.2 Variable projection (the closed-form readout used since Phase 3b)

| ID | Reference as reported | Identifier | Relevance to BIRN |
|---|---|---|---|
| R03 | Pereyra, Scherer and Wong (2006), variable projection applied to neural networks | DOI 10.1016/j.matcom.2006.06.017 | Eliminating the linear parameters analytically is established practice. |
| R04 | Kim and Lee, IEEE Transactions on Neural Networks | DOI 10.1109/TNN.2007.911739 | Variable projection inside Levenberg–Marquardt for feed-forward networks. |
| R05 | Newman, Ruthotto, Hart and van Bloemen Waanders, *Train Like a (Var)Pro*, SIAM Journal on Mathematics of Data Science (2021) | DOI 10.1137/20M1359511 | Gauss–Newton variable projection for the last affine layer of deep networks. |
| R06 | *A separable training algorithm based on nonmonotone trust-region method for Neural ODE* (2023) | DOI 10.1109/DDCLS58216.2023.10167249 | Variable projection applied explicitly to Neural ODEs — the closest precedent for our training procedure. |

### 2.3 Chemical-reaction neural networks applied to batteries

| ID | Reference as reported | Identifier | Relevance to BIRN |
|---|---|---|---|
| R07 | *Uncertain lithium-ion cathode kinetic decomposition modeling via Bayesian chemical reaction neural networks* (2024) | DOI 10.1016/j.proci.2024.105243 | CRNN for cathode thermal-decomposition kinetics with uncertainty. |
| R08 | *Chemical Reaction Neural Networks for fitting Accelerating Rate Calorimetry data* (2024) | DOI 10.1016/j.jpowsour.2024.235834 | CRNN for thermal-runaway calorimetry. |
| R09 | *Chemical reaction neural networks to map lithium-ion battery thermal runaway gas generation* (2025) | DOI 10.1016/j.xcrp.2025.102563 | CRNN for gas generation at several states of charge. |
| R10 | KA-CRNN (2026) | DOI 10.1016/j.est.2026.121853 | State-of-charge dependence of decomposition kinetics. |
| R11 | Electrochemical physical reservoir computing with gold-oxide formation/reduction in a three-electrode cell (2023) | none given | Physical electrochemical reservoir; digit classification. |
| R12 | Review of battery-inspired synaptic devices (2026) | none given | Neuromorphic devices based on ion insertion and redox processes. |

All four CRNN battery papers concern thermal decomposition and thermal runaway, not
cycle-to-cycle degradation or coulombic efficiency.

### 2.4 The Sakuu cells, degradation forecasting and coulometry

| ID | Reference as reported | Identifier | Relevance to BIRN |
|---|---|---|---|
| R13 | Uppaluri et al. (same group as the dataset), *Clustering and Prediction of Early Capacity Fade Trajectories in Lithium-Metal Batteries using Data-Driven Approaches*, J. Electrochem. Soc. (2026) | DOI 10.1149/1945-7111/ae63fa | Early features, clustering, then LSTM and Gaussian-process regression; reported about 3 % MAPE and GPR about twice as accurate as LSTM under their protocol. **Not comparable with `phase4b` numbers** (different metric, horizon, normalisation, splits). Whether full voltage curves are inputs is not established. |
| R14 | Attia et al., review of "knees" in ageing trajectories | none given | Several mechanisms produce knees; some internal states are almost invisible in routine signals. Consistent with, but not a validation of, our failure to anticipate the knee of an unseen design. |
| R15 | Severson et al. | none given | Reported 9.1 % test error for cycle life from the first 100 cycles; voltage-curve features more predictive than early capacity. |
| R16 | CC–CV transient indicator of lithium plating (2026) | none given | Reported to detect plating tens of cycles before capacity diverges. |
| R17 | Measurement-uncertainty study (2023) | DOI 10.1016/j.jpowsour.2023.232749 | Small temperature variations change capacity and CE even with ±0.1 °C control. |
| R18 | Dahn and co-workers, high-precision coulometry | none given | Thermal boxes with about ±0.05 °C stability. |
| R19 | Gyenes et al. | DOI 10.1149/2.0191503JES | CE temporarily above 1 from lithium moving to and from anode overhang regions. |
| R20 | Preprint evaluating time-series foundation models (Chronos, TimesFM and others) on 429 cells (2026) | none given | Zero-shot models reported to lose to simple extrapolation on capacity series unless a local trend is added. Preprint. |

The report found **no** publication establishing a 24 h oscillation of CE on cyclers without
a thermal chamber. The ≈ 22–24 h periodicity in `docs/DATA_AUDIT_SAKUU.md` therefore remains
our own observation with an unconfirmed cause.

### 2.5 Prior-art matrix of the BIRN-Plant specification (all `Reported`)

Source: `docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md` §3.2 (supplied by Carlos on
2026-12-10). That document states that its entries come from the same external search, that
the query log and licence audit were not available, and that it did not re-open every link.
Links are given there; none has been opened by a project member. Entries already listed
above (CRNN, RNCRN, formose reservoir, variable projection) are not repeated.

| ID | Reference as reported | Identifier | Consequence for BIRN-Plant |
|---|---|---|---|
| P01 | *difflow: Differentiable Flowsheets* (software; JAX unit operations, recycle, design optimisation; MIT licence reported) | github.com/jkitchin/differentiable-flowsheets | **Direct software overlap.** No claim of a first differentiable flowsheet or JAX unit-operation library. Not used or imported here. |
| P02 | Pattison et al., equation-oriented flowsheet simulation with pseudo-transient models (2014) | DOI 10.1002/aic.14567 | Graph composition of unit equations is established process engineering. |
| P03 | Flowsheet generation through hierarchical reinforcement learning and graph neural networks (2022) | DOI 10.1002/aic.17938 | Automated flowsheet topology is not new. |
| P04 | Physics-informed transfer learning for a chemical process network (2023) | DOI 10.1021/acs.iecr.3c01435 | Modular process learning and transfer have precedent. |
| P05 | Modular transfer learning for chemical process network modelling (2025) | DOI 10.1016/j.ces.2024.121087 | Comparator concept for transfer claims. |
| P06 | Atom-conserving chemical reaction neural networks (2024) | DOI 10.1016/j.proci.2024.105507 | Stoichiometric conservation is not a novelty claim. |
| P07 | Kan et al., *Physical Implementation of Reservoir Computing through Electrochemical Reaction*, Advanced Science (2021/2022) | DOI 10.1002/advs.202104076 | Electrochemistry as a computing substrate exists (probably the item R11 above). |
| P08 | de Vries and Príncipe, *The gamma model — A new neural model for temporal processing* (1992); *An analysis of the gamma memory in dynamic neural networks* (1994) | DOI 10.1109/72.279195 (1994 paper) | **Mathematically the tanks-in-series memory.** Mandatory comparison. Confirms the lead that §3 lists from memory. |
| P09 | Laguerre-domain modelling and identification of linear discrete-time delay systems (2020) | ScienceDirect link in the specification | Filter bases for delay systems are established. |
| P10 | Ji and Orosz, *Learning the dynamics of autonomous nonlinear delay systems* (2023); related Neural ODE delay study (2022) | proceedings.mlr.press/v211/ji23a.html ; DOI 10.1016/j.ifacol.2022.11.337 | Trainable delays are not novel by themselves. |
| P11 | Gu, Goel and Ré, structured state spaces (S4), preprint (2021) | arXiv:2111.00396 | Linear reactor networks are constrained state-space models. |
| P12 | Gu and Dao, Mamba, preprint (2023) | arXiv:2312.00752 | Input-dependent flow gates overlap with selective state-space models. |

Liquid time-constant and closed-form continuous-time networks (L08, L09), listed in the same
matrix, make adaptive time constants and solver avoidance established ideas.

## 3. Leads recalled from memory (`Memory`, to be searched)

The report lists "gamma memory" and "Laguerre filter" among its queries but reports no
finding for them. These leads matter because they bear directly on the residence-time idea:

- **Gamma memory / gamma delay line** (de Vries and Principe, early 1990s; now also
  `Reported`, see P08): a cascade of
  identical first-order low-pass stages with a trainable time constant, read out from taps.
  A line of `N` equal ideal tanks with tap readouts has exactly this structure: the impulse
  response at stage `k` is an Erlang (gamma) density, which is the 1/√N dispersion limit
  recorded in `docs/EXPLORATION.md` §1b.
- **Laguerre filter banks** as orthogonalised versions of the same cascade.
- **Linear chain trick / distributed delays** in mathematical biology (same kernels).
- **Golub and Pereyra (1973)**, the original variable projection paper for separable
  nonlinear least squares.

## 4. Search log

| Date | Index | Query | Hits screened | Kept | Notes |
|---|---|---|---|---|---|
| 2026-12-10 | General web search engine of an external AI assistant (run by Carlos). Not Google Scholar, Web of Science, Scopus or Semantic Scholar. | `"recurrent neural chemical reaction network" compartments transport trainable gradient descent` | 4–14 per batched query (as reported; not per-query counts) | see §1–2 | B1 |
| 2026-12-10 | same | `"chemical reaction neural network" Deng gradient descent DOI` | same | same | B1 |
| 2026-12-10 | same | `"chemical reaction network" trainable gradient descent compartment transport` | same | same | B1 |
| 2026-12-10 | same | `differentiable reaction network neural ODE compartmental chemical` | same | same | B1 |
| 2026-12-10 | same | `"reservoir computing" "plug flow" OR "tanks in series" OR "residence time distribution"` | same | none reported | B2 |
| 2026-12-10 | same | `"chemical reservoir computing" "delay line"` | same | none reported | B2 |
| 2026-12-10 | same | `"gamma memory" "gamma delay line" neural network` | same | none reported | B2; see §3 |
| 2026-12-10 | same | `"Laguerre" filter "reservoir computing" microfluidic delay` | same | none reported | B2; see §3 |
| 2026-12-10 | same | `"variable projection" "neural ODE"` | same | R06 | B3 |
| 2026-12-10 | same | `"variable projection" neural network training closed form last layer` | same | R03–R05 | B3 |
| 2026-12-10 | same | `"separable nonlinear least squares" recurrent neural network` | same | — | B3 |
| 2026-12-10 | same | `"differentiable ridge regression" closed-form readout neural network` | same | — | B3 |
| 2026-12-10 | same | Queries on Uppaluri/Onori, high-precision coulometry and batteries (exact strings not given in the report) | same | R13–R20 | B4 |

## 5. Assessment by this project (2026-12-10)

What the search changes, and what it does not.

1. **"Chemical or reaction networks can learn" is prior art.** Gradient-trained CRNs (L01,
   R01), recurrent CRNs (L05, L06) and a physical CSTR reservoir (L03) are reported as
   published. No novelty claim of this kind should be made.
2. **"Applied to batteries" is not novel by itself.** CRNNs are reported in battery thermal
   runaway and decomposition kinetics (R07–R10). Longitudinal degradation forecasting with
   reactor-structured models was not found, but our real-data result is negative
   (`phase4b-sakuu-forecast-v1`).
3. **The training procedure has a name and a literature**: variable projection / separable
   nonlinear least squares, including for Neural ODEs (R03–R06). Our Phase 3b gain is an
   application of a known technique; `docs/MATHEMATICS.md` §10 already attributes it to
   Golub–Pereyra variable projection.
4. **Not found: trainable transport and residence times as the main learned parameters, with
   a controlled comparison of reactor families.** This is an absence in a non-exhaustive
   search without scholarly indices, not a demonstrated gap.
5. **Two caveats to the report's main recommendation** (residence-time distributions as
   trainable memory kernels):
   - The report describes the trainable tubular experiment as in progress. It is finished:
     in `phase5a-trainable-pfr-v1` training the residence times did not improve the line,
     and tubular models were far behind GRU-16 on delay-10 and NARMA-10
     (`docs/EXPLORATION.md` §1b).
   - For inert lines the idea is mathematically the gamma memory (§3, from memory). Until
     that literature is searched, the linear residence-time line must be assumed to be a
     re-derivation of a known filter. Any contribution would have to come from the reactor
     parameterisation (positivity, conservation, interpretability), from nonlinear reactive
     extensions, or from the controlled comparison itself.
6. **Direction supported for the real data:** voltage-derived features, CC–CV behaviour and
   resistance proxies rather than raw per-cycle CE (R15, R16 and our own audit).
7. **Comparators to add if work continues:** Gaussian-process regression on early features
   as in R13 under a common protocol; Reactive SINDy (R02); simple trend baselines (R20).

## 6. Still open

- Open and check every `Reported` row at its DOI; fill the per-reference template below.
- L02, L04, L07–L11, L14: not checked at all.
- Search scholarly indices for gamma memory, Laguerre networks, distributed-delay reservoirs
  and tanks-in-series reservoirs before any statement about residence-time memory.
- Read the licence on the OSF record (DOI 10.17605/OSF.IO/5DQWG).
- Read R13 in full: inputs, splits and metric, to decide whether a like-for-like comparison
  is possible on the same 23 cells.

## 7. BIRN-Hybrid leads (`Memory`, 2026-12-14; no web access in this session)

Recalled by the agent without any search, for the BIRN-Hybrid specification (chemical
activations, interaction layers, residual chemical blocks). **All entries are leads to be
searched and opened**; authors, venues and years may be wrong. No DOI is given because none
was checked. What each lead implies for originality is stated because it determines what
BIRN-Hybrid may not claim.

| ID | Lead (as recalled) | Implication for BIRN-Hybrid |
|---|---|---|
| H01 | Boullé, Nakatsukasa and Townsend, *Rational neural networks*, NeurIPS (2020) | Trainable rational activations. Second-order, Michaelis–Menten and substrate-inhibition activations are rational functions: a rational activation is the mandatory control, and no "new activation family" may be claimed. |
| H02 | Molina, Schramowski and Kersting, *Padé Activation Units*, ICLR (2020) | Safe Padé activation `P(x)/(1 + |Q(x)|)`, the form used here for the `rational` baseline. |
| H03 | Bergstra et al. (2009, technical report on quadratic features) and Glorot and Bengio, AISTATS (2010) | Softsign `x / (1 + |x|)`. The odd extension of the second-order map *is* softsign (trainable scale): exact equivalence, tested. |
| H04 | Carlile et al., *inverse square root linear units* (ISRLU/ISRU), arXiv (2017) | `x / sqrt(1 + a x^2)` is the third-order map: exact equivalence, tested. |
| H05 | Jagtap, Kawaguchi and Karniadakis, adaptive activation functions, J. Comput. Phys. (2020); Apicella et al., survey of trainable activations, Neural Networks (2021) | Trainable per-unit activation parameters are established. |
| H06 | Manessi and Rozza, *Learning combinations of activation functions*, ICPR (2018); Ramachandran, Zoph and Le, *Searching for activation functions* (2017) | Mixtures and searches over activation functions are established (variant D, H7). |
| H07 | Liu et al., *KAN: Kolmogorov–Arnold Networks* (2024) | Learnable univariate functions on every edge; a broader form of trainable nonlinearity. |
| H08 | Jayakumar et al., *Multiplicative interactions and where to find them*, ICLR (2020); Kim et al., Hadamard low-rank bilinear pooling, ICLR (2017); Lin, RoyChowdhury and Maji, bilinear CNNs, ICCV (2015) | Multiplicative and bilinear layers; the `mult` control is the low-rank Hadamard form. The slow-reaction limit of A + B ⇌ P is a product: exact limit, tested. |
| H09 | Chrysos et al., *Π-nets: deep polynomial neural networks*, CVPR (2020) | Polynomial networks; control for polynomial interactions. |
| H10 | Dauphin et al., gated linear units (2017) | The catalytic map `a (1 − e^{−k e})` is a multiplicative gate. |
| H11 | Carandini and Heeger, *Normalization as a canonical neural computation*, Nat. Rev. Neurosci. (2012) | Competitive Michaelis–Menten binding is divisive normalization. |
| H12 | Hjelmfelt, Weinberger and Ross, chemical neural networks, PNAS (1991); Qian, Winfree and Bruck, DNA neural networks, Nature (2011) | Neurons built from chemical kinetics are old ideas; with R01 (Neural CRNs) and L05 (RNCRN), "chemistry as computation" is not new. |
| H13 | Psichogios and Ungar, hybrid neural network–first-principles models, AIChE J. (1992); Rackauckas et al., universal differential equations (2020) | Hybrid mechanistic–neural models are established; BIRN-Hybrid differs only in placing kinetics as generic layers. |
| H14 | Ji and Deng, CRNN (L01, `Reported`) | Neural networks whose weights are kinetic parameters, for mechanism discovery from concentration data; overlap with any claim of interpretable chemical layers. |

Searches to run before any manuscript: "chemistry-inspired activation function",
"Michaelis-Menten activation function", "mass-action neural network layer",
"reaction kinetics layer deep learning", "smooth minimum neural network layer",
"rational activation physics-informed", "autocatalytic activation function".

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
