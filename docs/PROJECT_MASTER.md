# BIRN — Bio-Inspired Reactor Networks

**Differentiable chemical reactor networks for scientific machine learning and dynamical systems**

| Field | Value |
|---|---|
| Proposed GitHub repository | `BIRN` |
| Proposed Python import | `birn` (check package-name availability before distribution) |
| Project lead | Carlos Humberto Guerrero Navarro |
| Planned scientific coauthor | Prof. Perla B. Balbuena, Texas A&M University |
| Document version | 0.1 — research and development specification |
| Date | December 8, 2026 |
| Status | Proposed research project; no implementation or benchmark results implied |
| Development model | AI-assisted, local or cloud execution, Git-based version control |

> **Purpose:** This is the initial master specification and handoff to an AI coding agent. Read it completely before modifying any files. Treat it as a living specification, not as a published README or evidence that the proposed method works. The planned coauthorship, author order, institutional affiliation, intellectual property, license, and public release must be reviewed and approved by the human researchers before publication. The repository name is proposed, not verified as reserved.

## 1. Instructions to the AI development agent

You are the scientific software engineering collaborator for BIRN. Help implement, test, benchmark, document, and critically assess the method. Carlos is responsible for scientific direction, interpretation, and approval of substantive decisions. The objective is a credible research library, not merely a convincing demo.

### 1.1 Language and communication

- Communicate with Carlos in **Spanish**, using clear, direct explanations and explaining unfamiliar computer science concepts in chemical engineering terms.
- Write **all repository content in English**: code, identifiers, docstrings, comments, Markdown documents, README, tests, notebook text, plots, axis labels, commit messages, issue descriptions, pull requests, release notes, and scientific manuscripts.
- Use concise Spanish progress reports: completed work, actual tests and numerical results, failures, files changed, commit status, outstanding risks, and next steps. Distinguish plans from completed work.
- Never fabricate numerical results, citations, tests, commits, remote operations, or hardware capabilities. Record negative results and failed runs.
- Propose defaults and implement reversible changes without unnecessary questions; request approval for irreversible actions, external transfers, changes to scientific scope, expenses, or public release.

### 1.2 Access and execution boundaries

Carlos will grant the agent access to a designated project folder. Inspect the current working directory, repository status, available hardware, and Python environment before acting. Modify only the authorized BIRN workspace. Do not modify unrelated research folders, existing repositories, global configurations, or user files. Do not remove uncommitted human work, use destructive Git commands, or overwrite data without authorization.

Local and cloud execution are both acceptable. Prefer small CPU tests first; use a GPU or cloud runner only when supported and useful. Carlos has experience with Windows, Anaconda Prompt, WSL2, and university HPC systems. Do not assume cloud access, HPC credentials, GPUs, or a particular allocation are available. Use authorized resources only, with explicit budgets and stopping rules for substantial runs. Never send unpublished TAMU research data or credentials to external services without permission. Never ask Carlos to paste passwords, tokens, private keys, or SSH keys into chat or source files.

### 1.3 Working method

1. Inspect the workspace and report what actually exists.
2. Write a small implementation plan and update `docs/ROADMAP.md` and `docs/STATUS.md` as the project progresses.
3. Implement in small, independently testable increments; run tests before moving to the next increment.
4. Commit meaningful changes on a working branch; push only to the confirmed BIRN repository with Carlos's authorization. Preserve local changes if a remote operation fails.
5. Maintain a run manifest and scientific decision log. Do not alter benchmark definitions after observing the held-out results without documenting a new experiment.
6. Explain blockers and proposed alternatives in Spanish. Do not claim a phase is complete until its acceptance checks pass.

## 2. Scientific motivation and research context

Conventional artificial neural networks typically combine affine transformations, nonlinear activations, and optimization by gradients. Recurrent models add state and feedback. BIRN investigates an alternative inductive bias: replace the ordinary computational unit with a small dynamical chemical compartment whose state evolves according to kinetic and transport equations. A network of these compartments resembles a colony of artificial bacteria.

BIRN is entirely computational. It does not require wet-lab experiments, engineered organisms, or the physical synthesis of any chemical. Artificial species can be dimensionless latent states. The biological inspiration is compartmentalization, selective transport, memory through internal state, metabolism, specialization, and eventual growth or removal of compartments. Do not imply that simulated compartments are actual living bacteria or that biological organisms use backpropagation.

Carlos's doctoral research includes lithium-metal SEI growth and plating/stripping using kinetic Monte Carlo (kMC), AIMD, electrochemical degradation, parameterized PINNs for Li–SPAN using a DFN-type continuum model, and computational materials discovery. His kMC work provides a possible mechanistic benchmark with cycle-resolved CE, reaction counters, inactive Li, SEI thickness, porosity, and surface mobility. These internal research assets are candidates for later validation, not assumed to be available or cleared for public release. The first public benchmark should use accessible experimental data and synthetic systems, allowing independent reproduction without private files.

The project should remain a bounded side project that complements existing doctoral priorities. It should initially establish viability on CPU with small problems and only expand if evidence justifies the effort.

### 2.1 Research questions

- Can compartmentalized reaction networks learn nonlinear input-output and temporal dynamics using trainable reaction rates and transport?
- Does compartmentalization outperform a single well-mixed chemical network with the same state or parameter budget?
- Which reactor types, kinetic laws, topologies, and time scales provide useful inductive biases?
- Can BIRN predict future coulombic efficiency (CE) across unseen battery cells, protocols, and operating conditions with useful accuracy, especially with limited training data?
- Does physically meaningful structure improve performance over purely latent reaction dynamics? Can measured intermediate states support mechanistic interpretation?
- Can pruning, duplication, and evolutionary search improve the accuracy-complexity trade-off relative to fixed networks?
- What is the computational price of integrating chemical dynamics, and when does it outweigh any benefit?

### 2.2 Hypotheses and falsification

| ID | Hypothesis | Evidence required / failure condition |
|---|---|---|
| H1 | Nonlinear reaction cells can learn nonlinear mappings and dynamic trajectories. | Beat trivial baselines on held-out synthetic data. Failure: no improvement after a documented reasonable optimization budget. |
| H2 | Multiple compartments offer benefits over a monolithic reaction network. | Matched state/parameter-budget comparison across independent seeds and tasks. Failure: no robust accuracy, stability, or efficiency benefit. |
| H3 | Chemical memory improves sample efficiency or long-horizon forecasting. | Learning curves and rollout errors compared with GRU/LSTM and continuous-time baselines. Failure: no reproducible advantage under equal information and tuning budgets. |
| H4 | Mechanistic constraints improve battery generalization. | Group-held-out cells/protocols plus physical consistency and auxiliary state validation. Failure: no gain or unjustified bias from incorrect physics. |
| H5 | Structural adaptation reduces complexity or improves performance. | Fixed, pruned, and duplication-enabled variants under matched total search budgets. Failure: benefit disappears after accounting for tuning and compute. |

Do not claim universal superiority or novelty. A negative outcome can be informative; prioritize reproducibility and a clear explanation of where the method fails.

## 3. Relationship to existing methods and literature

| Method | Core computation | Distinction from BIRN |
|---|---|---|
| MLP / ANN | Affine maps and nonlinear activations | BIRN may use integrated reaction dynamics as nonlinear transformations. |
| RNN / GRU / LSTM | Recurrent states, optionally gated | BIRN stores information in concentrations with explicit kinetic time scales. |
| Neural ODE | Trainable continuous-time vector field | BIRN is a structured subclass of differentiable dynamical systems, not a replacement for the general Neural ODE formalism. |
| Liquid Time-Constant network / CfC | Continuous-time or approximate closed-form recurrent dynamics | Strong comparison for adaptive time scales and computational efficiency. |
| PINN | A model trained with equation residuals and data constraints | BIRN may embed reaction balances directly and optionally add problem-specific physics losses. The two ideas are compatible. |
| CRNN | Reaction-structured neural model for mechanism discovery | Related kinetic parameterization; BIRN emphasizes modular compartments and forecasting. |
| Chemical reservoir computing | Rich chemical dynamics, often fixed reservoir and trained readout | BIRN can train internal kinetics and transport; include a frozen-reservoir ablation. |
| RNCRN | Molecular recurrent networks capable of approximating general dynamics | Direct prior art; compare carefully, especially modular structure, expressivity, and learned bifurcations. |
| Graph neural ODE / compartmental state-space model | Coupled graph-structured dynamical states | BIRN must justify what its chemical constraints add beyond generic graph dynamics. |

### 3.1 Verified starting references

These references are starting points, not an exhaustive systematic review. Create `docs/LITERATURE.md` with verified metadata, method, training target, reaction family, topology, physical vs simulated implementation, code availability, benchmark, limitations, and exact overlap with BIRN. Read full texts where accessible and check licenses before reusing code.

1. Ji and Deng, *Autonomous Discovery of Unknown Reaction Pathways from Data by Chemical Reaction Neural Network*, J. Phys. Chem. A (2021). https://doi.org/10.1021/acs.jpca.0c09316 — mass-action and Arrhenius-based mechanism discovery.
2. *Advanced Chemical Computing Using Discrete Turing Patterns in Arrays of Coupled Cells*, Frontiers in Chemistry (2020). https://doi.org/10.3389/fchem.2020.559650 — coupled CSTR models in linear, cyclic, and branched arrays; chemical logic and switching.
3. Baltussen et al., *Chemical reservoir computation in a self-organizing reaction network*, Nature 631, 549–555 (2024). https://doi.org/10.1038/s41586-024-07567-x — experimental formose reaction reservoir in a CSTR.
4. Yirik et al., *ChemReservoir — An Open-Source Framework for Chemically-Inspired Reservoir Computing* (2025 preprint). https://arxiv.org/abs/2506.04249 ; https://github.com/MehmetAzizYirik/ChemReservoir — chemically inspired stochastic reservoir computing; inspect actual implementation before claims or comparisons.
5. *Recurrent neural chemical reaction networks that approximate arbitrary dynamics*, Cell Systems (2026). https://pubmed.ncbi.nlm.nih.gov/42025162/ ; https://arxiv.org/abs/2406.03456 ; https://github.com/alexdack/recurrent_neural_chemical_reaction_networks — directly relevant approximation theory and computational examples.
6. *Recurrent neural chemical reaction networks trained to switch dynamical behaviours through learned bifurcations* (2026). https://pubmed.ncbi.nlm.nih.gov/42869459/ — learned transitions between dynamical regimes.
7. Chen et al., *Neural Ordinary Differential Equations* (2018). https://arxiv.org/abs/1806.07366 — differentiable continuous-time modeling.
8. Hasani et al., *Liquid Time-constant Networks* (2021). https://arxiv.org/abs/2006.04439 ; https://aaai.org/papers/07657-liquid-time-constant-networks/ — continuous-time recurrent models with varying time constants.
9. Hasani et al., *Closed-form Continuous-time Neural Models*. https://arxiv.org/abs/2106.13898 — efficient approximate continuous-time baseline.
10. Mitchell et al., *Adaptive prediction of environmental changes by microorganisms*, Nature (2009). https://doi.org/10.1038/nature08112 — anticipation and evolutionary adaptation; not proof of individual supervised learning.
11. *A heritable iron memory enables decision-making in Escherichia coli*, PNAS (2023). https://doi.org/10.1073/pnas.2309082120 — experimentally observed physiological memory across generations.
12. *Multi-Timescale Adaptation and Emergent Learning in Single Bacterial Cells*, PRX Life (2026). https://doi.org/10.1103/5zbg-8vll — single-cell experiments and modeling of history-dependent growth; motivates multiscale chemical memory.
13. Stanford/Sakuu lithium-metal cycling dataset article (2025). https://pmc.ncbi.nlm.nih.gov/articles/PMC12272929/ ; https://doi.org/10.17605/OSF.IO/5DQWG — 23 Li-metal/NMC811 cells, four designs, charge/discharge capacity and current/voltage records.
14. Microsoft BatteryML, ICLR 2024. https://github.com/microsoft/BatteryML — public battery benchmark tooling.

Search additional prior art on differentiable chemical reaction networks, chemical reaction neural networks, compartmental CRNs, coupled CSTR computation, graph neural ODEs, liquid networks, metabolic computing, bacterial reservoir computing, neural architecture search, pruning, and neuroevolution (NEAT). Search scholarly indexes consistently, record date and query, deduplicate DOIs, and distinguish peer-reviewed work from preprints. Do not present arbitrary field maturity scores as bibliometric statistics. The existence of RNCRNs and ChemReservoir means that chemical computing and recurrent chemical learning themselves are not novel. The novelty of the exact BIRN architecture remains an open question.

## 4. Mathematical specification

### 4.1 Compartment balances

Let compartment `i` have constant volume `V_i > 0`, a nonnegative concentration vector `c_i(t)` of length `m`, and a reaction stoichiometric matrix `S_i` of shape `(m, R_i)`. For equal species definitions across compartments, define:

```text
n_i = V_i c_i
 dn_i/dt = V_i S_i r_i(c_i, u, theta_i)
         + sum_j [J_(j->i) - J_(i->j)]
         + F_in,i c_in,i - F_out,i c_i
 dc_i/dt = (dn_i/dt) / V_i       # only for fixed volume
```

`n_i` is amount, `r_i` is a vector of volumetric rates, `J` is an amount flux, `F` is volumetric flow. For a directed edge `i -> j`, use `J_(i->j),s = g_(i->j),s c_i,s` with nonnegative conductance `g`. Subtract from source and add to destination exactly once. For passive symmetric membrane exchange between `i,j`, use a single net flux `g_ij,s (c_i,s - c_j,s)`; do not double-count directed and passive terms. Begin with unit volumes, nondimensional variables, and explicit equal-volume assumptions. Later support unequal volumes and volume balances for fed-batch models. CSTR flow must balance for constant volume. Do not silently combine internal transport and external throughflow in ways that create or destroy mass.

For each balanced moiety vector `w` satisfying `w^T S_i = 0`, a closed, non-flowing network must conserve `sum_i w^T n_i` to numerical tolerance. Not every arbitrary reaction conserves total concentration or mass. For a physical model, verify atom/charge/mass balance as applicable and include explicit sources/sinks or reservoirs. For a latent model, only claim mathematically enforced invariants, not physical chemical conservation.

### 4.2 Trainable kinetics

Start with integer stoichiometry and fixed reaction orders. For elementary mass-action reactions:

```text
r_l(c) = k_l * product_s c_s ** nu_reactant[s,l]
k_l = k_floor + softplus(raw_k_l)
```

Reversible reactions are two directed reactions with positive rate constants. Use stable numerical evaluation near zero; no arbitrary clipping of states as a substitute for a correct solver. Dimensionless normalized rates and time are acceptable in BIRN-General; record units and reference scales. If learning noninteger reaction orders later, call them empirical power-law kinetics rather than elementary mass action; constrain exponents and handle zeros carefully.

Optional kinetics (each requires tests for positivity, limits, and derivatives):

| Kinetic family | Rate example | Intended computational behavior |
|---|---|---|
| First-order conversion | `k*A` | Linear memory, decay, transfer |
| Bimolecular conversion | `k*A*B` | Multiplicative interactions |
| Catalytic conversion | `k*A*M` | State-dependent control |
| Michaelis–Menten | `Vmax*A/(Km+A)` | Saturation |
| Hill | `Vmax*A^h/(K^h+A^h)` | Cooperative thresholding |
| Inhibition | `k*A/(1+Ki*I)` | Gating |
| Autocatalysis | `k*A*B`, e.g. `A+B -> 2B` | Amplification; check boundedness |
| Arrhenius | `k_ref*exp[-Ea/R*(1/T-1/T_ref)]` | Temperature dependence for physical models |

For the first implementation use a four-species motif with reactions `A -> M_fast`, `M_fast -> A`, `A -> M_slow`, `M_slow -> A`, `A + M_fast -> P + M_fast`, `P -> A`. All conserve total unit moiety under equal weights, while the catalytic reaction is nonlinear. Use fast and slow reversible rates to create distinct memory scales; include a supply and drain only where explicitly modeled. Compare with a linear-only reaction ablation. Avoid designing a first-order-only network and calling it nonlinear. This motif is a proposed default, not established optimal chemistry.

### 4.3 Reactor families and topology

Implement in stages rather than all at once:

| Family | Definition and intended role | Priority |
|---|---|---|
| Batch | Closed during each integration interval; either reset between samples or carry state explicitly | MVP |
| CSTR | Constant-volume input/output with residence-time memory | MVP |
| Compartments with selective membrane transport | Species-specific edge permeability, optionally no external flow | MVP / next |
| Fed-batch | External supply and variable-volume balance if modeling physical concentration | Later |
| PFR / distributed system | Initially approximate with tanks in series; continuous advection/PDE is a separate later model | Later |
| Non-isothermal | Add energy balance and temperature-dependent kinetics | Optional |
| Stochastic reaction network | Gillespie or tau-leaping; uncertainty and discrete events | Research extension |
| Oscillatory / bistable / autocatalytic | Kinetic motifs, not distinct flow reactor classes | Research extension |

Topologies: one compartment, serial, parallel, ring, bidirectional chain, branched/star, grid, sparse random, dense recurrent. Use fixed edge masks first, then learn nonnegative conductances. A feedforward network of batch layers transfers outputs between stages with explicit reset/transfer semantics; simultaneous exchange between compartments is not strictly an isolated batch. Recirculation and selective membranes provide dynamic feedback. Keep parameter and state counts comparable; do not infer topological advantages from larger models.

### 4.4 Input, output and memory

For static tasks, encode features as nonnegative concentrations, integrate to a fixed terminal time, and use a learned readout. For signed features use positive/negative channels (`x_plus`, `x_minus`) or another documented nonnegative encoding; do not discard sign. For time series, use the observed input `u(t)` (piecewise constant or another causal interpolation) and advance from the previous state across each interval. A readout can be linear, logistic, or a small shared head; keep readouts comparable across ablations. Avoid a powerful decoder that hides the contribution of the reactor core.

```text
z_(n+1) = Integrate(f_theta, z_n, u_n, delta_t_n)
y_hat_(n+1) = Readout_phi(z_(n+1))
```

The analog of an LSTM cell state is `z`, but there is no claim of equivalent gating or guaranteed long-term memory. For first-order decay `tau=1/k`, and half-life is `ln(2)/k`. Initialize different species/compartments at different time scales. A closed network may lose memory through equilibration; feed/flow, reversible states, feedback and bistability are options to test. Do not assume arbitrary long-horizon gradients remain stable.

### 4.5 Initialization, learning, and constraints

- Train positive reaction rates, transport conductances, encoder/readout weights, and optionally nonnegative initial latent state. Initially freeze stoichiometry, reaction orders, topology, and volumes to reduce confounding.
- Compare log-uniform or log-normal random rates spanning relevant inverse time scales, single-scale random initialization, and physically informed initialization when real rate estimates exist. Select ranges using normalized time and solver diagnostics, not arbitrary broad values. Start with characteristic dimensionless rates roughly `0.1–10` per normalized time unit and vary in controlled ablations. This is a tunable numerical starting point, not a physical kinetic constant.
- A known kinetic law can be a structural prior while its coefficients remain unknown. Published physical values may be fixed, used as initial guesses, or regularized around measurements; document which case applies. No biological rate data are required for BIRN-General.
- Use `softplus` or bounded transformations for positive rates, bounded activity masks, rate regularization where justified, and gradient clipping only as a documented optimization safeguard.
- Optimize with autodiff through the numerical integration and Adam/AdamW. Evaluate optimizer alternatives and learning-rate sweeps only on validation data. A candidate loss is `L = L_data + lambda_phys L_phys + lambda_sparse L_sparse + lambda_reg L_reg`, with separate reported terms. Hard invariants embedded in the balances are not the same as soft penalties.
- Compare gradient computation against finite differences on small systems. Check sensitivity, solver convergence, NaNs, negative concentrations, stiffness, identifiability, and time scaling. Use multiple initializations, record distributions, and do not interpret fit parameters as unique mechanisms without additional evidence.
- Begin with RK4 at fixed steps for transparent tests and a differentiable adaptive nonstiff solver for production experiments. Add a stiff solver if diagnostics justify it. Compare precision and solver tolerances; use float64 reference runs for numerical checks. Explicit solvers may overshoot zero; design and test remedies rather than silently clamping.

### 4.6 Model variants

- `BIRN-General`: latent species and generic chemical dynamics; battery mechanisms not supplied. Primary test of architecture.
- `BIRN-Physics`: interpretable problem-specific states and balances where defensible, with optional physics residuals or auxiliary supervision. Primary test of physics-informed benefits.
- `BIRN-Reservoir`: fixed dynamics, train readout only. Tests the need for end-to-end learning.
- `BIRN-Evolving`: outer-loop architecture adaptation after fixed models are established.
- `BIRN-Linear`: first-order-only control. A monolithic CRN and disconnected compartment controls are mandatory.

## 5. Evolution, growth, death, and specialization

Do not add population dynamics to the MVP. First establish a differentiable fixed-size network, then consider:

1. **Soft activity / pruning:** train `a_i = sigmoid(raw_a_i)` with a sparsity penalty. In a predictive latent model, gate contributions and/or reaction activity. For conservative models, any transport gating must be shared by source and destination; disabling a compartment must not delete stored material. Freeze and physically remove persistently inactive units only under a documented state-transfer or isolation policy. Refit and re-evaluate.
2. **Duplication:** duplicate useful compartments at discrete outer-loop checkpoints. For amount-based conservative models, partition volume and amounts between daughters (e.g., half each) and split edge/readout contributions where necessary. For latent models, preserve output as closely as possible at duplication and test continuity. Copy kinetic parameters and apply small controlled mutations. Do not assume duplication creates a biological organism.
3. **Topology evolution:** add or remove edges, mutate reaction motifs, and select candidates by validation objective plus complexity/compute penalties. Compare random search and fixed-size baselines under equal total budgets. Hard discrete choices are outer-loop decisions, not ordinary gradients.
4. **Optional continuous population model:** `db_i/dt = [mu_i(u,c)-delta_i] b_i` with nonnegative biomass, explicit nutrient/resource costs and dilution terms where appropriate. This is a distinct research model, not required for architectural pruning. If volume changes, account for amount-to-concentration conversion and division mass balance.
5. **Stochastic extension:** use Gillespie or tau-leaping only after deterministic benchmarks. Exact jump trajectories are not generally differentiable by standard pathwise backpropagation; explore gradient estimators, moment approximations, or derivative-free optimization separately.

The biological inspiration includes history-dependent growth and heritable physiological memory, but the training objective and selection mechanism are artificial. Compare cost and utility, not biological realism alone.

## 6. First applied benchmark: battery coulombic efficiency

### 6.1 Target and protocols

The first applied scientific question is future CE prediction for lithium-ion and lithium-metal cycling. For a conventional full cell and matched cycle boundaries:

```text
CE_n = Q_discharge,n / Q_charge,n      # fraction
CE_percent = 100 * CE_n
CE_loss = 1 - CE_n                    # dimensionless inefficiency
```

For Li plating/stripping protocols, use `Q_strip / Q_plate` with the exact experimental convention (including reservoir/modified Aurbach protocols where relevant). Do not pool full-cell CE, Li||Cu CE, and Li||Li protocol-dependent quantities as if identical. For Carlos's internal kMC model use its documented event/electron accounting; do not assume equivalence with experimental ratios without verifying. CE is not capacity retention, energy efficiency, or state of health. CE can fluctuate, and observed values above 100% may arise from protocol, history, or measurement effects; do not silently clip or remove them. Model signed inefficiency if needed. Physical bounds are only appropriate where the specific protocol and measurement support them.

Primary task: given the first `K` observed cycles of a held-out cell plus available metadata and future operating conditions if known, predict subsequent CE for horizons `H`. Start with `K=10, 20, 50` and `H=10, 25, 50` cycles, subject to data coverage. Predeclare minimum usable length and report cohort attrition. A separate task can predict CE from operating conditions without early observations. Distinguish conditional forecasts using known future protocols from forecasts with unknown future conditions. Evaluate free rollout, not only one-step teacher-forced predictions. Use both cycle number and elapsed time/charge throughput when available; do not treat cycles as equal durations without justification.

### 6.2 Public data priorities

| Source | Use | Link |
|---|---|---|
| Stanford/Sakuu Li-metal/NMC811 | First Li-metal pilot: 23 cells, 4 configurations | https://osf.io/5dqwg/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12272929/ |
| Battery Archive | Li-ion cell aging across available chemistries and protocols | https://batteryarchive.org/ |
| BatteryML | Dataset preparation and reference methods, where charge/discharge capacity is present | https://github.com/microsoft/BatteryML |
| Additional Li-ion source | Candidate randomized NMC/NCA/LFP dataset, inspect cycle completeness before use | https://doi.org/10.1016/j.dib.2025.111531 |
| Internal kMC runs | Optional mechanistic and synthetic validation; explicit approval required | Local controlled data, not a public dataset |

Do not assume every BatteryML dataset contains reliable CE or both capacities. Inspect the raw data and protocol before choosing a second corpus. With 23 Li-metal cells, use cautious group-based evaluation and uncertainty reporting; large numbers of correlated cycles do not imply many independent cells.

Build a reproducible acquisition/processing script. Check original licenses, attribution, terms, permitted redistribution, checksum, dataset version, and provenance before adding any file. Keep raw data out of Git by default. Store URLs, manifests, scripts, and small licensed example fixtures; never publish internal simulation outputs or private datasets without consent. No external scraping with credentials or restricted access.

### 6.3 Data schema and leakage prevention

Canonical table: `dataset_id`, `cell_id`, `protocol_id`, `chemistry`, `cycle_index`, `elapsed_time_s`, `charge_capacity_Ah`, `discharge_capacity_Ah`, `ce_fraction`, `temperature_K`, `charge_rate_C`, `discharge_rate_C`, `current_A`, `areal_capacity_mAh_cm2` (where applicable), and missingness/quality flags. Additional features are optional and must be known at the forecast origin or explicitly provided as future controls. Store original metadata and units separately. Avoid mixing C-rates and current densities as if interchangeable.

- Reconstruct CE only for valid matched cycles, handling zero/near-zero denominators and formation/diagnostic cycles explicitly. Report exclusions, not just clean data.
- Use groups defined by physical cell; no random split of cycles from the same cell across train and test. Prefer grouped nested cross-validation or a fixed grouped train/validation/test split if sufficient cells; use leave-one-configuration-out when feasible. Keep the test groups untouched during model selection.
- Fit preprocessing/scaling on training cells only. Build windows after grouping. Do not use future capacities to encode the target; compute rolling features causally. Do not fit a held-out cell's initial state using its future labels.
- Compare early-history conditioning across models using identical observations, masks, and metadata. Report within-distribution and held-out-protocol performance separately.

### 6.4 Mechanistic extension for existing research

For lithium-metal BIRN-Physics, possible states include accessible lithium, inactive Li, cumulative side-reaction charge, SEI inventory/passivation, available electrolyte and morphology descriptors. Their units, source terms and coupling must derive from an explicit simplified model. A simple candidate observation equation for a plating/stripping protocol is `Q_strip = Q_plate - Q_irreversible + Q_recovered`, with charge accounting defined per protocol and normalized correctly. Do not count SEI consumption and inactive Li twice. A full-cell CE model requires its own electrode/charge balance. CE alone cannot uniquely identify underlying reactions; use extra observables, priors, uncertainty analysis, and internal kMC validation.

Carlos's kMC work includes a LiFSI/F5DEE electrolyte system, surface mobility sweeps (main `k0` conditions 0.05, 0.5, 10, 100), plating/stripping and electrolyte decomposition counters, SEI morphology and inactive Li. Do not disclose actual unpublished results in public documentation; use authorized independent trajectories and more mobility conditions/seeds, split by whole trajectory and condition, and do not treat four main conditions as a broad dataset. For Li–SPAN, a future use case could compare accessible active sulfur vs polarization-related degradation using curve registration and continuum/PINN outputs. This is outside the MVP and must not assume those latent quantities are uniquely identifiable from CE.

## 7. Benchmark design and metrics

### 7.1 Synthetic prerequisites

| Task | Purpose | Suggested metrics |
|---|---|---|
| Analytic first-order and second-order batch reactions | Validate integration and gradients | Absolute/relative errors, mass residual |
| Two-compartment passive exchange | Validate conservation and unequal volume handling | Total amount error, analytic convergence |
| XOR and simple nonlinear regression | Static expressive capability | Accuracy, MSE |
| Controlled delay / NARMA-10 | Temporal memory | NRMSE, rollout error |
| Lotka–Volterra or controlled nonlinear oscillator | Dynamic trajectories | RMSE, phase/frequency error |
| Mackey–Glass / Lorenz / nonisothermal CSTR | Advanced generalization, chaos or regime change | Short-horizon error and statistical dynamics; no unrealistic long-horizon pointwise claims |

Generate synthetic data using independent, verified reference code with defined noise, seeds, initial conditions and train/test parameter ranges. Avoid inverse crime: do not use the exact same discretization and model family as both generator and predictor for every experiment. Evaluate noise and missing observations where meaningful.

### 7.2 Reference models and ablations

MVP baselines: persistence / last value, moving average or simple exponential trend, regularized lag-feature regression, MLP, GRU or LSTM, generic Neural ODE, one BIRN batch-chain and one coupled CSTR/membrane network. Add XGBoost, CfC/LTC, fixed reservoir, CRNN/RNCRN reproduction or documented fair approximation, graph-structured Neural ODE, and simple mechanistic battery state-space models as resources permit. A PINN baseline is appropriate only when a defensible equation system and comparable data are available; do not use an unrelated DFN voltage PINN as a CE baseline.

Ablations: linear-only vs nonlinear reactions; one compartment vs many with matched total states; no transport vs selective exchange; fixed vs trainable kinetics; homogeneous vs heterogeneous time scales; learned vs fixed topology; generic vs physics-informed; random vs informed initialization; soft pruning vs fixed network; duplication with equivalent compute. Test 1, 4, 8, 16 compartments first, each with 4 species, then expand to 32/64 only if justified. Compare chain, ring, sparse, grid, parallel and dense only after the pilot is stable. Avoid a full Cartesian hyperparameter sweep; staged screening and equal tuning budgets are preferred.

### 7.3 Reporting requirements

- CE MAE/RMSE in percentage points and, optionally, ppm of CE (fraction times 1e6; 0.01 percentage point = 100 ppm). Report cell-level macro averages and error by horizon. Avoid MAPE on near-zero inefficiency. Include persistence-relative improvement and residual plots.
- Report parameter count, latent dimension, training and inference wall time, solver steps/function evaluations, compile time separately, peak memory, hardware, precision and failure rate. Compare budgets and accuracy/compute Pareto fronts, not accuracy alone.
- Report independent seeds (pilot at least 3, final target 5 or more where affordable) and cell-level uncertainty intervals. Use paired cell-level errors or grouped bootstrap; do not treat repeated cycles as independent samples. Do not overstate significance for small cohorts.
- Learning curves: predefined fractions such as 20%, 50%, 100% of training cells (or trajectories), using nested groups where feasible. Assess forecast horizon, robustness to missing/noisy inputs, distribution shift and physical consistency.
- Plot per-cell forecasts and aggregate errors, early-history vs future, calibration if uncertainty is predicted, state trajectories, rate distributions, conservation residuals, and ablations. All figures and tables must be generated from stored run artifacts; no invented curves.
- Each run records Git SHA, data version/checksum, split ID, config, random seeds, dependency versions, solver, hardware, timestamps, metrics, and failure reason. Save predictions and metadata in machine-readable format. No post hoc test-set selection of winners.

## 8. Software architecture and proposed API

Use Python and the existing scientific ecosystem. Do not reimplement JAX, autodiff, GPU kernels or a general ODE library from scratch. The target is a focused reusable library with a scikit-learn-like interface, while retaining a functional JAX core for research users.

Preferred stack: JAX (array operations/autodiff/JIT), Diffrax (ODE solvers), Optax (optimization), NumPy/SciPy (reference checks), pandas or Polars (data processing), scikit-learn (baselines and evaluation), matplotlib (figures), pytest, Ruff and optionally a type checker. Consider Equinox or another lightweight JAX module library only if it simplifies serialization and parameter handling. Verify current compatible versions and record a reproducible lock/environment file; do not install unbounded dependencies or promise Windows GPU support. CPU first; Linux/WSL2 or a supported Linux cloud environment for GPU if needed. Consult official installation instructions: https://docs.jax.dev/en/latest/ ; https://docs.kidger.site/diffrax/ ; https://optax.readthedocs.io/en/stable/ .

Proposed public API (illustrative; not implemented):

```python
from birn import ReactorNetwork, ReactorConfig, TrainingConfig

model = ReactorNetwork(
    reactor=ReactorConfig(kind="cstr", n_species=4, kinetics="mass_action"),
    n_reactors=8,
    topology="ring",
    seed=42,
)
model.fit(X_train, y_train, config=TrainingConfig(epochs=200))
prediction = model.predict(X_test)
forecast = model.forecast(history=history, controls=future_controls, horizon=25)
model.save("artifacts/model")
```

Define input shapes, time masks and forecast semantics explicitly before implementing. For irregular data expose time coordinates and controls. Provide a `simulate` method that returns internal trajectories without requiring training. Use serializable configs, safe parameter storage, explicit PRNG keys and immutable/pure numerical core. Avoid unsafe pickle loading for untrusted artifacts. A reaction parser may be added later; initially explicit stoichiometric arrays are easier to validate.

Proposed repository structure:

```text
BIRN/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── environment.yml
├── .gitignore
├── .github/workflows/ci.yml
├── docs/
│   ├── PROJECT_MASTER.md
│   ├── ROADMAP.md
│   ├── STATUS.md
│   ├── LITERATURE.md
│   ├── MATHEMATICS.md
│   ├── DECISIONS.md
│   ├── BENCHMARK_PROTOCOL.md
│   └── DATA_POLICY.md
├── src/birn/
│   ├── __init__.py
│   ├── kinetics.py
│   ├── stoichiometry.py
│   ├── reactors.py
│   ├── transport.py
│   ├── topology.py
│   ├── solvers.py
│   ├── encoding.py
│   ├── readout.py
│   ├── network.py
│   ├── training.py
│   ├── metrics.py
│   └── evolution/                 # later
├── tests/
├── configs/
├── examples/
├── benchmarks/
│   ├── synthetic/
│   ├── batteries/
│   └── baselines/
├── scripts/
├── data/                          # raw/processed ignored; manifests tracked
├── artifacts/                     # ignored large output; summaries tracked selectively
└── notebooks/                     # lightweight, reproducible examples
```

Create only files needed for the current milestone. Add `LICENSE` and `CITATION.cff` when researchers approve terms and attribution; don't fabricate ORCIDs, affiliations, author approval, or copyright ownership. The public README should describe implemented functionality, not all proposed features as if completed.

## 9. Local / cloud / GitHub workflow

Carlos normally uses **Anaconda Prompt** for local environment management and Git commits/pushes. Give commands for that interface, not Bash-only syntax unless explicitly labeled WSL2/Linux. Use a new repository named `BIRN` under Carlos's confirmed GitHub account. Do not create a remote in an unknown organization or reuse an existing remote. Verify the project directory and repository status before issuing commands. Start with a private repository and release publicly after review; Carlos may explicitly authorize a different visibility choice.

### 9.1 Initial setup (Windows Anaconda Prompt)

The following commands are templates to run only after confirming folder, remote ownership and dependency compatibility. If using a cloud coding agent, create the private remote or have Carlos create it, then use a fresh clone of that same repository. Do not initialize both an unrelated local history and a remote initialized with README unless you reconcile them deliberately.

```bat
conda create -n birn python=3.11 -y
conda activate birn
python --version
git --version
```

For an existing empty remote (replace placeholder with confirmed username; use normal GitHub authentication):

```bat
cd /d C:\path\to\your\projects
git clone https://github.com/YOUR_GITHUB_USERNAME/BIRN.git
cd BIRN
git status
```

For a genuinely new local folder instead, only if an empty remote already exists or will be created:

```bat
cd /d C:\path\to\your\projects
mkdir BIRN
cd BIRN
git init -b main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/BIRN.git
```

After the agent creates `pyproject.toml` and the development extras, install and test:

```bat
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -c "import jax; print(jax.devices())"
```

If native Windows JAX installation is unsupported for the selected versions or a GPU is unavailable, report the limitation, then use CPU with a compatible build or WSL2/Linux as appropriate. Do not change system-wide drivers or configurations without approval. For cloud environments, use the same source revision, pinned dependencies, configs, and dataset manifests. Document device/precision differences.

### 9.2 Commits and synchronization

Once the initial files and tests exist, inspect changes before staging. Do not blindly stage datasets, credentials, or unrelated files.

```bat
git status
git diff
git add README.md AGENTS.md pyproject.toml environment.yml .gitignore docs src tests
git diff --cached --stat
git commit -m "chore: initialize BIRN research package"
git push -u origin main
```

Adjust the staged paths to files that actually exist. Only push to confirmed remote with authorization. Subsequent work should use short branches such as `feat/reactor-core`, `feat/transport`, `bench/ce-pilot`, `research/evolution` and reviewed pull requests or Carlos-approved merges.

```bat
git switch main
git pull --ff-only
git switch -c feat/reactor-core
REM After changes and tests, stage explicitly selected paths.
git add src/birn/reactors.py tests/test_reactors.py
git commit -m "feat: implement differentiable batch reactor"
git push -u origin feat/reactor-core
```

Before alternating between cloud and local, push authorized finished work and pull/reconcile on the other machine. If branches diverge, stop and explain; never force-push or reset human changes. Use GitHub Actions for small Linux CPU tests (and Windows smoke tests if feasible); expensive training is opt-in, not automatic on every commit. Store large results locally or in approved artifact storage rather than Git history. Keep `.env`, credentials, virtual environments, caches, raw/processed private data, and large model artifacts in `.gitignore`. Maintain small reproducible fixtures and public experiment manifests.

### 9.3 Responsible publication and attribution

Planned research contributors: Carlos Humberto Guerrero Navarro and Prof. Perla B. Balbuena. The public author list and contribution roles must reflect actual contributions and approval (e.g., CRediT for methodology, software, validation, supervision and writing where appropriate). Do not imply that Prof. Balbuena has endorsed BIRN yet. Do not create author signatures, coauthor Git trailers, or commits under her identity without authorization. Use Carlos's configured Git identity only for his authorized commits. AI assistance is not authorship; disclose it according to institution, journal, and repository policy.

Review TAMU/TEES and funding/IP obligations, especially if university compute or existing project data are used. Consider BSD-3-Clause, MIT, or Apache-2.0 as license candidates only after authorization; private development does not automatically grant public rights. Separate code license from dataset licenses. Before publication, scrub credentials, unpublished data and internal identifiers, review third-party licenses, citations and claims, and obtain coauthor approval. Public research releases should include exact reproduction commands, version/tag, limitations and citation metadata. Consider archiving an approved release through Zenodo or an equivalent service.

## 10. Phased roadmap and acceptance gates

The following is an indicative 9–12 week side-project plan, not a guaranteed schedule. Advance based on evidence and available time. Battery data audit can run in parallel with early development so CE remains the first applied target. Keep the initial deliverable narrow; do not build a web app or a large evolutionary system before the numerical core is verified.

| Phase | Work | Acceptance gate |
|---|---|---|
| 0 — Setup and prior art | Private BIRN repo, environment, master spec, literature matrix, data inventory, basic CI | Confirmed workspace/remote, clean CPU environment, source references and public data provenance; no unauthorized publication |
| 1 — Mathematical core (weeks 1–2) | Stoichiometry, first/second-order reactions, batch/CSTR, conservative transport, simple topology, RK4 and adaptive solver, gradient tests | Analytic reference errors and conservation within predeclared tolerances; finite-difference gradients agree; no unexplained negative states; tests and reproducible example pass |
| 2 — Trainable fixed networks (week 3) | Encoder/readout, optimizer, XOR/nonlinear regression and memory task, baseline persistence/MLP/GRU | Held-out performance exceeds trivial baseline on at least one nonlinear and one temporal task; otherwise debug and document rather than expand |
| 3 — Topology and comparison (week 4) | Single vs compartmental, chain/ring/sparse, batch vs CSTR, rate initialization, fixed vs trained kinetics, Neural ODE | Matched-budget comparison with actual error, cost and seed variability; explain where compartmentalization helps or fails |
| 4 — CE benchmark (weeks 5–6) | Public Li-metal data, grouped splits, CE baselines, BIRN-General; second Li-ion dataset if viable | Verified cycle accounting, leakage tests, per-cell/horizon results, independent reproducibility, no fabricated claims |
| 5 — Scientific extensions (weeks 7–8) | BIRN-Physics, approved kMC auxiliary states, pruning and duplication in separate experiments | Mechanistic claims supported by auxiliary evidence; structural changes conserve amounts where required and are compared at matched search cost |
| 6 — Library and dissemination (weeks 9–12) | Stable API, docs, examples, CI, benchmark configs, reproducible releases, paper outline | Fresh clone/install/test and example reproduction; final claims reflect evidence; coauthor/IP/license/publication approval |
| 7 — Optional future research | PFR, fed-batch, stochastic kinetics, temperature, learned motifs, population dynamics, Li–SPAN or other applications | Specific research question, justified cost and independent validation; not required for initial release |

Suggested go/no-go after Phase 4: continue toward a methods paper only if the benchmark reveals a reproducible advantage or an informative systematic trade-off (e.g., fewer data, greater robustness, interpretability supported by evidence, or accuracy/compute efficiency). Otherwise release a small exploratory library if approved and document limitations. A polished interface alone is not proof of scientific contribution.

## 11. Validation checklist and reproducibility

- [ ] Analytic batch decay and second-order reaction convergence.
- [ ] CSTR steady-state and transient reference solution.
- [ ] Passive transport conservation, direction and unequal-volume accounting.
- [ ] Nonnegative rate transformations and feasible state trajectories; documented solver failure behavior.
- [ ] Closed-network moiety conservation; open-system source/sink accounting.
- [ ] Gradient finite differences in float64; test declared relative/absolute tolerance and report actual errors.
- [ ] Deterministic fixed-seed CPU execution within numerical tolerance; document device differences.
- [ ] Shape checks for batched sequences, irregular time grids and missing masks.
- [ ] No target leakage, train-only preprocessing, group-disjoint split tests.
- [ ] Baselines and matched-budget ablations with stored configs and predictions.
- [ ] Train/validation/test separation, held-out rollout, and cell-level uncertainty.
- [ ] Fresh environment install, unit tests, integration tests, example scripts and CI.
- [ ] Data provenance, software licensing, coauthor approval, public release review.

For numerical unit tests select scale-aware tolerances in advance (e.g., float64 analytic reference absolute error `1e-7` and relative error `1e-5` for simple normalized fixtures, conservative amount residual `1e-8` when solver precision supports it); adjust only with a recorded numerical justification. Do not impose these blindly on large or stiff experiments. Report actual solver tolerances, step-size sensitivity and invariant residuals.

## 12. Expected deliverables and potential publications

Initial deliverable: a small tested Python package, a reproducible synthetic benchmark, a public-data CE pilot, comparison tables/plots, and English documentation suitable for a scientific GitHub portfolio. The project should demonstrate scientific software engineering, differentiable simulation, graph-based dynamical systems and rigorous experimental design. Do not promise positive results.

Potential methods manuscript (subject to evidence): **Bio-Inspired Reactor Networks: Differentiable Compartmental Chemical Dynamics for Scientific Machine Learning**. Candidate application manuscript: **Coulombic Efficiency Forecasting in Lithium Batteries Using Differentiable Reaction–Transport Networks**. These are provisional titles, not submission commitments. A single integrated paper may be more appropriate if results support it; avoid splitting contributions artificially.

Possible scientific contribution: a systematic investigation of trainable compartmental reaction networks, topology and chemical memory, evaluated against strong existing continuous-time and recurrent methods. The name BIRN does not establish a new class of universal approximators or theoretical result. Do not claim novelty without a full prior-art review.

## 13. Immediate execution order for the AI agent

When Carlos supplies this document and authorizes access to a folder, **start with Phase 0 and the minimum Phase 1 prototype**, not the entire roadmap in one operation.

1. In Spanish, report current folder, Git status/remote (redact any embedded credential), Python/Conda status, CPU/GPU visibility, and proposed environment. If no remote exists, explain how to create the private `BIRN` repo and obtain Carlos's confirmation before pushing.
2. Place this document at `docs/PROJECT_MASTER.md` inside the project. Create short English `AGENTS.md`, `README.md`, `docs/STATUS.md`, `docs/DECISIONS.md`, `docs/ROADMAP.md`, and minimal package metadata. Keep internal research context private; before a public release, create a sanitized public version of this specification.
3. Implement the smallest reference engine: `A -> B`, `A+B -> P` (with correct conserved moieties), two-compartment diffusion, one fixed-volume CSTR and the four-species nonlinear motif. Unit-test analytical solutions, transport and gradient checks. Do not begin battery training until these pass.
4. Build a minimal trainable static nonlinear example and then a small time-series example. Record exact commands and measured results. Audit the public Li-metal dataset in parallel when authorized; do not add raw data to Git.
5. Present the implementation and test summary in Spanish with English file names, changes, metrics, limitations and exact Anaconda Prompt commands for Carlos to reproduce or commit. Use small meaningful commits and sync the approved new GitHub repository as the work progresses.

**First milestone definition of done:** a fresh user can install the CPU package, run tests, simulate an analytic reaction and a two-compartment exchange, reproduce a small differentiable training example, and inspect actual numerical results without relying on private data. No claim that BIRN beats LSTM, predicts battery CE, or is novel until those experiments have been performed and verified.

---

*End of initial project master specification. Update the decision log whenever the implementation deviates from this document.*
