# BIRN-Plant — Differentiable Chemical Process Networks

**Research background, mathematical specification, experimental protocol, and implementation handoff**

| Field | Value |
|---|---|
| Date | December 10, 2026 |
| Version | 0.1 — reconstructed research and implementation proposal |
| Repository | Existing `BIRN` repository; not a new repository |
| Working extension | `BIRN-Plant` (provisional name) |
| Project lead | Carlos Humberto Guerrero Navarro |
| Planned scientific collaborator | Prof. Perla B. Balbuena, Texas A&M University; authorship subject to approval and actual contributions |
| Intended reader | AI coding agent referred to by Carlos as Fable 5.2; provider-independent instructions |
| Status | Proposed extension; no new implementation or benchmark results claimed |

> Read this document in full before changing the repository. It supplements, rather than replaces, `docs/PROJECT_MASTER.md`. This is an English implementation-ready reconstruction from the available December 10 Deep Research report, the December 9 internal results file, and the preceding design discussion. The originally announced downloadable file was unavailable. This is not a verbatim recovery of that file. The literature review is targeted, not systematic, and source metadata and licenses not established by the available report must be checked before publication or code reuse.

## 0. Immediate instructions for the agent

1. Communicate with Carlos in **Spanish**. All repository changes, code, tests, identifiers, docstrings, documentation, plots, commits, issues, and manuscript text must be in **English**.
2. Work within the already authorized BIRN workspace, locally or in its authorized cloud environment. Do not create a separate repository or replace the existing BIRN implementation. Preserve all prior results, experiments, branches, and uncommitted human work.
3. Start by reading `AGENTS.md`, `docs/PROJECT_MASTER.md`, `docs/STATUS.md`, `docs/EXPLORATION.md`, `docs/LITERATURE.md`, `docs/ROADMAP.md`, relevant source files, benchmark configurations, and tests if present. Discover the actual layout instead of assuming the proposed paths below exist.
4. Audit the existing trainable tubular reactor experiment before implementing another version. Reuse validated primitives, solvers, training code, data splits, and benchmark harnesses. Resolve differences through a decision record, not by overwriting earlier experiments.
5. Inspect Git status, remote identity (without displaying credentials), active branch, Python/Conda environment, dependency versions, hardware, and baseline tests. Use CPU-first pilots. Do not install global dependencies, assume a GPU, or consume HPC/cloud resources without explicit budget approval.
6. Phase 0 and the minimum Phase 1 are the first authorized scope to propose and execute when Carlos grants workspace access. Stop after reporting their results for review; later phases are a roadmap, not permission to run all experiments. Ask before expensive runs, external uploads, remote pushes, changing the project license, or publication.
7. Never invent scientific results, code execution, citation verification, commit hashes, or remote status. Record failures and negative evidence. A clean negative result is a successful research deliverable.
8. Treat institutional data, unpublished kMC/DFN/AIMD work, and draft authorship as private unless approved. Public release requires human review of authorship, institutional policies, IP, data rights, third-party licenses, and manuscript claims.

## 1. Research concept and motivation

BIRN originally asks whether artificial chemical compartments can replace or complement conventional neural computational units. BIRN-Plant extends that question from a colony of reactors to a heterogeneous chemical process flowsheet. A reactor, mixer, delay line, separator, membrane, or valve becomes an operator in a trainable dynamical system.

The key distinction is the **purpose of the flowsheet**. Conventional process simulation computes the behavior of a real or proposed plant; differentiable process design optimizes that plant. Here, the virtual plant is itself a learning architecture for generic input-output tasks and scientific time series. Its internal quantities can be dimensionless pseudo-species, not actual chemical concentrations. A second, explicitly physical mode may enforce real conservation laws and map states to independently validated electrochemical quantities.

A useful architecture should exploit process engineering as an inductive bias, not merely rename conventional operations. A mixer combines signals; a CSTR stores exponentially fading history; a PFR-like delay retrieves past inputs; a reaction combines signals nonlinearly; a valve adjusts memory; a separator routes channels; a recycle introduces feedback. None of these components is automatically novel. The scientific question is whether the composition creates measurable advantages over simpler equivalent models in appropriate settings.

### 1.1 Primary question

Can heterogeneous, differentiable networks of reaction, transport, accumulation, mixing, and separation operators learn nonlinear temporal systems with a better accuracy–data–compute–interpretability tradeoff than matched generic dynamical models?

### 1.2 Falsifiable hypotheses

| ID | Hypothesis | Critical counterexample or control |
|---|---|---|
| H1 | Distributed residence-time operators improve memory at fixed state budget. | Tapped delay, gamma memory, diagonal linear SSM, and matched ESN perform equally well or better. |
| H2 | Combining delay, fading memory, and nonlinear kinetics improves temporal interactions. | Delay + MLP or explicit lag-product features explain all gains. |
| H3 | Analytic updates substantially reduce the solver overhead of original BIRN. | Matched end-to-end throughput remains poor after JIT warmup and fair solver settings. |
| H4 | State-dependent valves provide useful adaptive retention. | Matched gated SSM, coupled-gate RNN, GRU, or LTC/CfC obtains the same benefit. |
| H5 | Chemical/process constraints improve small-data learning or physical extrapolation. | A simpler constrained state-space or mechanistic model achieves the same accuracy and constraint satisfaction. |
| H6 | Modular units permit useful transfer, diagnostics, or topology adaptation. | A monolithic CRN or unstructured model with the same states, constraints, and parameter budget performs comparably. |

Reject or narrow hypotheses when evidence requires it. Universal approximation, the existence of a gradient, a small in-distribution improvement, or a chemically named state is not sufficient evidence of a useful new architecture.

## 2. Existing BIRN evidence and implications

The following numbers come from `BIRN_resultados_y_busqueda.md` (December 9, 2026), which attributes them to repository artifacts. They are **internal reported results**, not independently replicated here. Audit exact configurations and source data before comparing new results.

| Experiment | Reported outcome | Implication |
|---|---|---|
| Analytical core tests | Errors 1e-11 to 1e-16; conservation residual ≤2e-15 | Preserve numerical implementation and tests. |
| Automatic gradients | Relative finite-difference error 4.9e-8 | Differentiation works in tested cases. |
| Platform check | 61/63 metrics bitwise identical across tested Windows/Linux runs | Record platform-specific deviations; do not require bitwise equality everywhere. |
| XOR | BIRN accuracy 0.825; linear version 0.498 | Nonlinear kinetics can be useful; not proof of superiority. |
| Friedman regression | BIRN R² 0.952, Neural ODE 0.950, MLP 0.943; approximate noise ceiling 0.96 | Competitive but no strong practical advantage. |
| Variable projection | Friedman R² 0.72 → 0.95; NARMA-10 NRMSE 0.68 → 0.50 | Retain and fairly compare closed-form readout training. |
| NARMA-10 | GRU-16 0.036; BIRN 0.42–0.52; GRU-4 0.55 | Major temporal learning deficit relative to strong GRU. |
| Runtime | BIRN training 20–40 times slower than GRU | Optimize analytic transitions before scaling. |
| Compartments vs monolithic CRN | Equivalence proof and numerical agreement ~1e-10 | Compartmentalization alone is not a new expressivity class. |

Exploratory fixed-reservoir results (32 states, linear readout, NRMSE):

| Operator | Delay 3 | Delay 10 | NARMA-10 |
|---|---:|---:|---:|
| Tubular approximation, 32 inert tanks in series | 0.007 | 0.61 | 0.47 |
| ESN-32 | 0.11 | 0.87 | 0.62 |
| Original CSTR chain | 0.32 | 0.91 | 0.56 |
| Exothermic CSTR | 0.69 | 0.90 | 0.56 |
| Brusselator | 0.74 | 0.92 | 0.58 |

The tubular approximation is a finite cascade with a distributed residence-time kernel, **not an ideal PFR**. The short-delay result motivates a targeted study, not a general claim that transport dominates kinetics. Reproduce this experiment with identical inputs, washout, normalization, readout, state counts, and splits; inspect the difference between the two reported CSTR chains before interpreting it.

Battery evidence: 23 Stanford/Sakuu Li-metal/NMC811 cells; robust cycle CE scatter 0.16–0.64 percentage points (pp) compared with typical inefficiency ~0.15 pp; 17–61% of cycles reportedly exceed 100% CE. A 22–24 h peak or harmonic was observed; ambient temperature is an unverified hypothesis. Twenty-cycle accumulated CE reduced reported scatter to ~0.05 pp. Leave-cell-out capacity retention errors were 2.9–3.3% for GRU vs 4.8–5.1% for BIRN; leave-group-out mean-curve baseline 5.3–6.1% vs BIRN 6.2–6.3%. Persistence was strongest for smoothed inefficiency (~0.12 pp). Unexpected knees remained difficult. Reported file/article discrepancies (G3 rate assignments, G4 cutoff, and cycle-count range) require source-level verification. An initial synthetic physical calibration also lost to GRU (3.9 vs 0.83 pp); the planned formal synthetic experiment had not yet been frozen or executed. Do not treat that calibration as a completed benchmark.

**Decision:** prioritize generic memory, efficient operators, and meaningful baselines. Return to batteries only after a credible generic or physically constrained advantage, or a separately justified mechanistic research question.

## 3. Literature and novelty assessment

### 3.1 Evidence boundaries

The December 10 Deep Research report identified the sources below through targeted public web searches, publisher and repository pages, PubMed, arXiv, and GitHub. The exact historical query log, screening counts, full-text extraction, and complete license audit were not included in the available report. Do not invent those details. The linked records are grounded in the report; this reconstruction has not independently re-opened every link. Bibliographic fields and licenses marked unconfirmed must be verified by the agent before a paper or third-party code reuse. A public repository does not by itself authorize copying its code.

Classification: **A** = chemistry or process-like dynamics as computation; **B** = modeling/design of actual processes; **C** = mathematical or optimization precedent. Some works span categories.

### 3.2 Prior-art matrix

| Work and link | Class | Relevant mechanism or training | Consequence for BIRN-Plant |
|---|---|---|---|
| [difflow: Differentiable Flowsheets](https://github.com/jkitchin/differentiable-flowsheets); [documentation](https://kitchingroup.cheme.cmu.edu/differentiable-flowsheets/docs/index.html) | B | JAX modular differentiable flowsheets, unit operations, recycle and design optimization. Software project; MIT license reported by Deep Research; verify exact revision and license. | Direct software overlap. Do not claim first differentiable process flowsheet or first JAX unit-operation library. Evaluate whether reuse is appropriate, but do not import a large dependency by default. |
| [Pattison et al., equation-oriented flowsheet simulation and optimization using pseudo-transient models](https://doi.org/10.1002/aic.14567), 2014 | B | Coupled equations and flowsheet solution; published journal work. | Graph composition and algebraic/differential equations are established process engineering. |
| [Flowsheet generation through hierarchical reinforcement learning and graph neural networks](https://doi.org/10.1002/aic.17938), 2022 online | B | Learned process synthesis and graph representations. | Automated flowsheet topology is not new; optimize for learning tasks, not conventional process yield or economics. |
| [Modeling and Control of a Chemical Process Network Using Physics-Informed Transfer Learning](https://doi.org/10.1021/acs.iecr.3c01435), 2023 | B | Physics-informed transfer learning for process networks. | Modular process learning and transfer have precedent; distinguish architecture from target process. |
| [A modular transfer learning approach for complex chemical process network modeling](https://doi.org/10.1016/j.ces.2024.121087), 2025 issue | B | Modular learning of chemical process networks. | Strong comparator concept for transfer claims. |
| [Ji and Deng, Autonomous Discovery of Unknown Reaction Pathways from Data by Chemical Reaction Neural Network](https://doi.org/10.1021/acs.jpca.0c09316), 2021; [code](https://github.com/DENG-MIT/CRNN) | A/C | Mass-action/Arrhenius structured network learns reaction pathways and kinetic parameters. | Learned chemical kinetics and structured reaction networks are established. |
| [Robust mechanism discovery with atom conserving chemical reaction neural networks](https://doi.org/10.1016/j.proci.2024.105507), 2024 | A/C | Conservation in CRNN mechanism discovery. | Stoichiometric conservation is not a stand-alone novelty claim. |
| [Dack, Qureshi, Ouldridge and Plesa, Recurrent neural chemical reaction networks that approximate arbitrary dynamics](https://doi.org/10.1016/j.cels.2026.101572), Cell Systems 2026; [PubMed](https://pubmed.ncbi.nlm.nih.gov/42025162/); [code](https://github.com/alexdack/recurrent_neural_chemical_reaction_networks) | A/C | Molecular recurrent architecture designed to approximate broad classes of dynamics. | Major direct scientific precedent. Inspect its equations and training to determine overlap in compartments and transport; do not claim first recurrent chemical learner. |
| [Recurrent neural chemical reaction networks trained to switch dynamical behaviours through learned bifurcations](https://pubmed.ncbi.nlm.nih.gov/42869459/), 2026 | A/C | Learned changes in dynamical regimes. | Adaptive or switching chemical dynamics have precedent. |
| [Chemical reservoir computation in a self-organizing reaction network](https://doi.org/10.1038/s41586-024-07567-x), Nature 2024; [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11254755/) | A | Physical formose reaction in CSTR processes time-varying inputs; reservoir readout. | Real chemical reactor computing is established. Compare fixed-reservoir variants and trainable internals separately. |
| [Kan et al., Physical Implementation of Reservoir Computing through Electrochemical Reaction](https://doi.org/10.1002/advs.202104076), Advanced Science, online 2021/issue 2022 | A | Physical electrochemical reaction dynamics as reservoir. | Electrochemistry can already be a computing substrate. This is distinct from predicting battery degradation. |
| [The gamma model — A new neural model for temporal processing](https://www.sciencedirect.com/science/article/pii/S0893608005800358), de Vries and Príncipe, 1992; [An analysis of the gamma memory in dynamic neural networks](https://doi.org/10.1109/72.279195), 1994 | C | Cascaded recursive memory and delayed history representation. | Very close mathematical precedent to tanks-in-series memory. Mandatory comparison, not an optional citation. |
| [Laguerre-domain Modeling and Identification of Linear Discrete-time Delay Systems](https://www.sciencedirect.com/science/article/pii/S240589632031658X), 2020 | C | Filter basis for delay systems. | Compare compact filter banks and acknowledge established time-delay representations. |
| [Ji and Orosz, Learning the dynamics of autonomous nonlinear delay systems](https://proceedings.mlr.press/v211/ji23a.html), 2023; [related Neural ODE delay study](https://doi.org/10.1016/j.ifacol.2022.11.337), 2022 | C | Trainable delays and nonlinear dynamical model. | Trainable PFR-like signal delays are not novel by themselves. |
| [Gu, Goel and Ré, Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396), 2021 preprint; S4 | C | Structured continuous/discrete state-space parameterization. | Linear reactor networks are constrained SSMs. Compare with simple matched SSMs before full S4. |
| [Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), 2023 preprint; [code](https://github.com/state-spaces/mamba) | C | Input-dependent state-space parameters and efficient sequence processing. | Adaptive flow gates overlap conceptually with selective SSMs. A small matched selective SSM is the essential control; full Mamba optional. |
| [Hasani et al., Liquid Time-constant Networks](https://arxiv.org/abs/2006.04439), 2020 preprint | C | State/input-dependent continuous-time dynamics. | Adaptive time constants are established. |
| [Hasani et al., Closed-form Continuous-time Neural Models](https://arxiv.org/abs/2106.13898), 2021 preprint | C | Efficient closed-form approximation of continuous-time neural dynamics. | Solver avoidance is established; compare accuracy and runtime. |
| [Training Two-Layered Feedforward Networks With Variable Projection Method](https://doi.org/10.1109/TNN.2007.911739), 2008 | C | Separable nonlinear least squares and closed-form linear readout. | Variable projection is established. |
| [Newman et al., Train Like a (Var)Pro](https://doi.org/10.1137/20M1359511), 2021; [preprint](https://arxiv.org/abs/2007.13171) | C | Efficient neural network training with variable projection. | Use as optimization background and a fair alternative for baselines. |

Additional references to check in Phase 0: Neural ODE ([arXiv:1806.07366](https://arxiv.org/abs/1806.07366)); Universal Differential Equations ([arXiv:2001.04385](https://arxiv.org/abs/2001.04385)); reservoir computing/ESN; NARX and Volterra models; Wiener/Hammerstein block-oriented system identification; port-Hamiltonian/bond-graph compositional systems; neural architecture search; physical computing with coupled flow or reaction-diffusion systems. These are follow-up leads, not a completed full-text review. The available report also mentions a differentiable adsorption study with a January 2027 issue date; verify its actual online publication date before citing it as available in December 2026.

### 3.3 Claims that must not be made

- First differentiable chemical plant, reactor neural network, chemical computer, or electrochemical reservoir.
- First trainable delay, gamma-memory cascade, adaptive time constant, analytic recurrent update, or closed-form output optimization.
- New universal approximation capability merely because compartments or unit operations have chemical names.
- Physical interpretability of generic latent pseudo-species without measurements, identifiability, and mechanistic validation.
- Novelty by absence of a result in a targeted search. No comprehensive patent or freedom-to-operate assessment has been done.

### 3.4 Candidate contribution

A defensible contribution may be a controlled study of heterogeneous process-inspired dynamical primitives: analytically efficient composition, residence-time distributions as inductive biases, conservative routing, nonlinear reaction interactions, adaptive memory, and explicit comparisons against mathematically equivalent architectures. A software package or negative benchmark may also be valuable even if the model does not beat GRU. The targeted report did not identify a clearly identical comprehensive benchmark; this is not proof that none exists.

### 3.5 Search continuation protocol

Use the following as **proposed queries**, not a fabricated record of historical searches:

```text
"differentiable flowsheet" JAX unit operations optimization
"chemical process" "unit operations" learning architecture
"chemical reaction neural network" compartments transport gradient
"recurrent neural chemical reaction network" compartmental
"reservoir computing" chemical reactor plug flow delay line
"tanks in series" "gamma memory" temporal processing
"residence time distribution" trainable memory neural network
"trainable delays" neural delay differential equation
"state space model" adaptive time constant continuous gating
"variable projection" neural ODE recurrent network
"block oriented" system identification Wiener Hammerstein nonlinear memory
"port-Hamiltonian" compositional learning dynamical systems
"electrochemical reservoir computing" battery degradation
```

For each query log actual date, index, exact string, returned and screened counts where accessible, deduplication method, inclusion/exclusion reasons, DOI or stable link, publication status, what is trained, datasets, reported metrics, baseline, source code and license at inspected revision, and specific overlap. Do not claim Google Scholar, Scopus, or Web of Science access unless actually used. Audit the older master document's bibliography, including the RNCRN and bacterial-learning references, without silently changing claims. For each potentially conflicting source, read the method rather than relying on keywords. Keep this record in `docs/LITERATURE.md` or a linked separate appendix.

## 4. Mathematical specification

### 4.1 Two semantics: signals and physical material

Define a directed graph $\mathcal G=(\mathcal V,\mathcal E)$ with typed input/output ports. Each vertex is a unit with internal state $x_i$, parameters $\theta_i$, and a transition or algebraic map. Each edge communicates an output to a compatible input. Use two explicit modes:

- `signal`: units process dimensionless latent features. Fan-out may copy signals; readout may have signed weights. A pseudo-concentration is not a measured chemical species. Conservation is a local property only where deliberately imposed.
- `physical`: edges carry nonnegative volumetric flow $Q_e$ and species molar flux $\mathbf j_e=Q_e\mathbf c_e$ with consistent species order and units. Fan-out requires a conservative splitter. Every stream is accounted for once. Observations may copy measurements, but not material. Internal state stores amounts $\mathbf n_i=V_i\mathbf c_i$. Do not mix the two semantics implicitly.

For a perfectly mixed physical compartment,

$$
\frac{d\mathbf n_i}{dt}=\sum_{e\in\mathrm{in}(i)}\mathbf j_e-\sum_{e\in\mathrm{out}(i)}\mathbf j_e+V_i S_i\mathbf r_i(\mathbf c_i,\theta_i)+\mathbf J_i^{\mathrm{membrane}}.
$$

External feeds and withdrawals are explicit boundary edges. With constant-density flow and fixed volume, enforce $\sum Q_{in}=\sum Q_{out}$; variable volume requires $\dot V_i=\sum Q_{in}-\sum Q_{out}$ and the quotient rule $\dot{\mathbf c}_i=(\dot{\mathbf n}_i-\mathbf c_i\dot V_i)/V_i$. A fixed-volume state update is not valid for an unbalanced physical flow.

For any conserved moiety vector $w$ with $w^T S_i=0$ for all units, internal material exchange cancels and

$$
\frac{d}{dt}\sum_i w^T\mathbf n_i=\sum_{e\in\mathrm{external\ in}}w^T\mathbf j_e-\sum_{e\in\mathrm{external\ out}}w^T\mathbf j_e.
$$

Include inventory in transport holdup where applicable. Total molar amount is not generally conserved by chemical reaction; atoms, mass, or appropriate moieties are conserved. A reaction such as $A+B\to P$ does not conserve the unweighted sum of molecules.

With dynamic states $x$, algebraic stream variables $z$, input $u$ and readout $g$, the general representation is

$$\dot x=f_\theta(x,z,u,t),\qquad 0=h_\theta(x,z,u,t),\qquad \hat y=g_\phi(x,z,u).$$

Feed-forward algebraic subgraphs can be evaluated in topological order. An instantaneous recycle may create a DAE or an implicit fixed-point equation. Reject unsupported algebraic cycles in the MVP; later solve them only with a well-posed differentiable implicit solver and convergence checks. A true ideal delay carries a history function, not simply a finite-dimensional ODE state. Finite delay buffers are discrete approximations. Dynamic recycle with explicit holdup is preferable for early experiments.

### 4.2 Encoding, time and outputs

For arbitrary signed inputs, use either a signed signal mode or dual-rail nonnegative encoding $u^+=\max(u,0)$ and $u^-=\max(-u,0)$, with $u=u^+-u^-$. A smooth alternative is $u^+=\operatorname{softplus}(u)$ and $u^-=\operatorname{softplus}(-u)$, whose difference equals $u$. Count both rails as states/channels. Fit normalization only on training data. Prefer bounded nonnegative input maps when kinetic stability requires them, and disclose changes to information content.

Define $t_j$, interval $\Delta t_j=t_{j+1}-t_j>0$, and piecewise constant input $u_j$ over $[t_j,t_{j+1})$. Define whether predictions are made before or after state update; use the same convention for all baselines. For next-step prediction, observing $u_j$ is allowed but observing $y_{j+1}$ is not. Missing history is represented by a documented initial condition, padding/mask, or washout shared across models. Never access future samples during interpolation. Reset hidden state between independent trajectories.

### 4.3 Algebraic mixer and splitter

For compatible streams,

$$Q_o=\sum_j Q_j,\qquad \mathbf c_o=\frac{\sum_j Q_j\mathbf c_j}{Q_o},\quad Q_o>0.$$

In signal mode use $w_j=\operatorname{softmax}(a)_j$ and $z=\sum_j w_j u_j$. This is a convex combination, not a general signed affine layer. In physical mode handle zero total flow as a zero-flux inactive stream with an explicit composition convention; do not add arbitrary epsilon to a mass balance. A conventional splitter uses fractions $\beta_k\ge0$, $\sum_k\beta_k=1$, with $Q_k=\beta_k Q_{in}$ and identical concentration across outlets. A species-selective ideal separator uses

$$j_{s,k}=\alpha_{s,k}j_{s,in},\qquad \sum_k\alpha_{s,k}=1.$$

All outlet fluxes must be retained in physical accounting. Concentration additionally requires consistent outlet flows. These are bookkeeping constraints, not a guarantee that an actual membrane or separation is thermodynamically feasible. In signal mode a gate can route channels without claiming mass conservation.

### 4.4 CSTR as an exact fading-memory unit

An inert, fixed-volume mixed tank with balanced flow and constant input over a step satisfies

$$\dot m=a(u-m),\qquad a=Q/V=1/\tau.$$

Its exact zero-order-hold update is

$$m_{j+1}=f_jm_j+(1-f_j)u_j,\qquad f_j=e^{-\Delta t_j/\tau}.$$

Implement with $1-f=-\operatorname{expm1}(-\Delta t/\tau)$ to avoid cancellation. This is positivity-preserving for nonnegative inputs, a convex combination, and stable for positive $\tau$. At zero flow, memory is unchanged. Prefer the rate $a$ or time constant $\tau$ as the trainable parameter rather than independently learning non-identifiable $Q,V$ in signal mode. Use $\tau=\tau_{min}+(\tau_{max}-\tau_{min})\sigma(\rho)$ with bounds in units of the task clock, chosen using the training horizon and sampling rate only.

The impulse response is $h(t)=\tau^{-1}e^{-t/\tau}$ for $t\ge0$. A parallel bank of $K$ tanks uses different $\tau_k$ to cover multiple timescales. Initialize log-spaced across a prespecified range, then compare fixed, random, and learned time constants. Read out all $K$ states. Track duplicate/saturated time constants and the effective rank of the resulting feature matrix.

### 4.5 PFR-inspired pure delay versus tanks in series

For ideal inert plug flow at constant velocity $v$,

$$\partial_t c+v\partial_z c=0,\quad c(0,t)=u(t),\quad c(L,t)=u(t-L/v),$$

once the inlet history reaches the outlet; before then use the initial spatial profile. In signal mode a causal delay is sufficient. On a regular grid, write $\tau/\Delta t=d+\alpha$, $d=\lfloor\tau/\Delta t\rfloor$, $0\le\alpha<1$, and

$$z_j=(1-\alpha)u_{j-d}+\alpha u_{j-d-1}.$$

This interpolated delay is piecewise differentiable with respect to $\tau$, except at knots; do not pretend it exactly differentiates a discrete integer index. Test away from knots and report boundary behavior. Use fixed-size causal history buffers compatible with JIT, bounded trainable delays, and explicit masks. Count buffer size, including all channels, in memory/state accounting; taps alone are not the storage cost. On irregular grids use timestamp-aware causal interpolation with documented tie/endpoint policy. No time-varying velocity plug-flow claim from a naive $u(t-\tau(t))$; variable velocity requires integrating transit along characteristics. Physical-mode ideal delay also requires material inventory bookkeeping; initially implement as a signal-only primitive.

For $N$ identical tanks in series with total mean residence time $T$, stage rate $a=N/T$:

$$\dot c_1=a(u-c_1),\qquad \dot c_k=a(c_{k-1}-c_k),\quad k=2,\ldots,N.$$

The outlet residence-time density is

$$E_N(t)=\frac{a^N t^{N-1}e^{-at}}{(N-1)!},\qquad \mathbb E[t]=T,\quad \operatorname{Var}[t]=T^2/N.$$

As $N$ increases with fixed $T$, dispersion decreases, approaching a pure delay in the ideal limit. For finite $N$ it is a gamma filter, not plug flow. Heterogeneous stage rates produce a different residence-time distribution. Train total $T$ first; per-stage $\tau_k$ only after matched controls. Permit taps at stages and optional interpolation in signal mode, while documenting what interpolation means.

For the coupled linear cascade $\dot x=Ax+Bu$, exact discretization under piecewise-constant input is

$$x_{j+1}=A_d x_j+B_d u_j,\quad A_d=e^{A\Delta t},\quad B_d=\int_0^{\Delta t} e^{As}B\,ds.$$

Use an augmented matrix exponential or stable analytic coefficients. Avoid $A^{-1}$ when singular or ill-conditioned. A sequential pass of independent exact CSTR updates with upstream state frozen is generally **not** the exact simultaneous cascade transition. If using operator splitting, label it approximate and quantify its convergence. Cache constant transitions per parameter update where possible; benchmark gradients and compilation cost. A scan or convolution implementation is acceptable if it matches the reference and timing convention.

### 4.6 Nonlinear reaction primitives

For a batch conversion $2A\to 2B$ with event rate $r=k_{event}A^2$ and $\dot A=-2r$, define $k=2k_{event}$ explicitly as the effective disappearance coefficient. Then

$$\dot A=-kA^2,\qquad A(t)=\frac{A_0}{1+ktA_0},\qquad B(t)=B_0+A_0-A(t).$$

A single channel $f(x)=x/(1+\kappa x)$ with $\kappa=kt$ is a saturating chemical activation for $x\ge0$. It is not a general-purpose signed activation. In physical units $k$ has inverse concentration per time units, and $ktx$ is dimensionless. Learn $\kappa$ in signal mode; $k$ and duration are not separately identifiable from this map. For first-order reversible or irreversible reactions, reuse analytic transitions where available. For a general mechanism use mass action $r_l=k_l\prod_s c_s^{\nu^-_{sl}}$, $S=\nu^+-\nu^-$, positive rate parameters and fixed valid stoichiometry. Trainable kinetic order or topology is a separate model class and must be labeled accordingly.

The proposed nonlinear temporal interaction uses a reversible reaction $A+B\rightleftharpoons P$ in a CSTR. Feed concentrations $a_{in}=u(t)$ and $b_{in}=u(t-\tau_p)$ (or encoded nonnegative channels) coexist in the same inlet composition; $p_{in}=0$. With common dilution $1/\tau_c$,

$$r=k_f AB-k_r P,$$
$$\dot A=(a_{in}-A)/\tau_c-r,$$
$$\dot B=(b_{in}-B)/\tau_c-r,$$
$$\dot P=-P/\tau_c+r.$$

In a weak-reaction, quasi-steady regime, $A\approx a_{in}$, $B\approx b_{in}$ and

$$P\approx \frac{k_f}{1/\tau_c+k_r}a_{in}b_{in}.$$

If $k_r\tau_c\ll1$, this reduces to $P\approx k_f\tau_c u(t)u(t-\tau_p)$. It is an illustrative approximation, not a general exact multiplication or proof of NARMA performance. The full dynamics have additional memory, depletion, and reversibility. Compare them against an explicit lag-product feature and a matched bilinear dynamic unit. Integrate the nonlinear system with the existing verified solver or a tested positivity-preserving split scheme, not a silent Euler approximation. Use a reference adaptive solver to assess errors and stiffness.

### 4.7 Selective transfer, adaptive valves and recycle

For neutral passive species exchanged between two well-mixed compartments, use $J_s=P_s A_m(c_{s,1}-c_{s,2})$, with equal-and-opposite molar flux in amount balances; $P_s$ has velocity units, $A_m$ is area. The simple linear law is an idealization; charged species may require electrochemical potential, electroneutrality, migration, and solvent coupling. Do not claim it is a physical electrochemical membrane without those checks. For constant volumes $V_1,V_2$, the concentration difference decays at rate $P_s A_m(1/V_1+1/V_2)$ and weighted inventory is conserved. Use this exact two-compartment solution for tests.

A valve-controlled CSTR uses $a_j=a_{min}+(a_{max}-a_{min})\sigma(g_\psi(u_j,m_j))$, or a saturating regulator $a_j=a_{max}I_j/(K+I_j)$ for $I_j\ge0,K>0$. Hold $a_j$ fixed over one step:

$$m_{j+1}=e^{-a_j\Delta t_j}m_j+(1-e^{-a_j\Delta t_j})u_j.$$

This is exact for the frozen coefficients, not the continuous nonlinear ODE with a continuously changing gate. Compare frozen-step refinement to a fully integrated reference. It is a coupled forget/input gate, not a complete LSTM with independent gates, candidate transformation, and output gate. The mathematical comparator is a gated leaky integrator or selective diagonal SSM. Physical mode requires balanced inflow/outflow; a closed valve must not cause mass disappearance.

For signal-mode delayed recycle, $v_j=(1-\gamma)u_j+\gamma z_{j-1}$ with $0\le\gamma<1$ and $z_j$ generated by the downstream unit. In physical mode use an actual splitter, external feed, return stream, and holdup, with conservation checks. Bound recycle fractions away from unstable extremes initially; nonlinear feedback can be unstable even if individual units are stable. Reject instantaneous algebraic loops in Phase 1. Add sparse delayed feedback only after feed-forward baselines are understood.

### 4.8 Mathematical equivalences and identifiability

Constant-coefficient inert units and linear routing form a structured linear time-invariant SSM $\dot x=Ax+Bu$, $y=Cx+Du$. With zero initial state the output is convolution with $Ce^{At}B$ plus feedthrough. Nonnegative transport produces restricted Metzler-like state matrices; stable outflow-connected networks have decaying modes, while a closed conservative network can retain a zero eigenvalue. A pure ideal delay is a special history operator, not a finite-dimensional rational transfer function. A bank of inert tanks, mixers and constant separators is linear; it cannot learn XOR without a nonlinear encoder/readout or nonlinear internal unit. Label where the nonlinearity comes from.

Separately learned $V,Q$ may be non-identifiable because only $Q/V$ appears; a batch map depends on $kt$; reaction and readout scaling can compensate each other; equivalent compartments can be permuted. Delay estimates below the sampling resolution are weakly identifiable. Inspect parameter profiles, sensitivity singular values, seed variability, and intervention response. Report effective time constants rather than claiming unique physical volumes or rates. A state with a chemical name is not evidence of a real mechanism.

## 5. Architecture and software design

### 5.1 Smallest useful architecture

```mermaid
flowchart TD
    U[Input sequence] --> D[Causal delay bank]
    U --> C[Parallel exact CSTR bank]
    U --> R[Nonlinear reaction features]
    D --> R
    C --> R
    D --> H[Feature concatenation]
    C --> H
    R --> H
    H --> Y[Linear or ridge readout]
```

Begin with direct feature concatenation in signal mode, explicitly not physical mixing. Preserve the same readout capacity in ablations. Initial state budgets: 4, 8, 16, 32 latent states, plus report actual buffer memory separately. Start with one or two delay taps, two or four time constants and a small reaction block. Avoid building a general flowsheet solver before the simple architecture works. Retain original BIRN as a baseline and backward-compatible API.

Define model variants: `plant_linear` (inert memory, linear readout), `plant_delay`, `plant_cstr_bank`, `plant_hybrid` (delay + fading memory + reaction), `plant_gated`, `plant_recycle`, `plant_physics` (physical constraints and named states only when validated). Each has explicit trainable/frozen parameters. Include readout-only fixed-reservoir and end-to-end variants. Do not make the hybrid automatically larger than all controls.

### 5.2 Implementation contract

Use JAX arrays and pure functions compatible with the existing codebase. Static graph/config objects must not be mutated inside traced functions. Prefer `lax.scan` for recurrent sequence rollout, `vmap` for independent trajectories, and JIT at a sensible boundary. Use exact updates for linear primitives and the existing Diffrax integration only when needed. Separate state, trainable parameters, and static topology. Use explicit random keys and masks. Support float64 for scientific validation; compare float32 only after error checks. Do not enable global settings at import time if that conflicts with the existing library.

Illustrative API, not a claim that these classes exist:

```python
from birn.plant import Plant, CSTRBank, DelayBank, ReactionUnit

plant = Plant(mode="signal")
plant.add("delays", DelayBank(max_delay=32, n_taps=2, trainable=True))
plant.add("memory", CSTRBank(n_states=4, tau_bounds=(0.1, 100.0)))
plant.add("reaction", ReactionUnit(kind="reversible_bimolecular"))
plant.connect("input", "delays.in")
plant.connect("input", "memory.in")
plant.connect("input", "reaction.a")
plant.connect("delays.tap0", "reaction.b")
plant.set_readout(["delays.out", "memory.out", "reaction.out"], kind="ridge")
# Fit with the existing project training API, adapted after the audit.
```

Actual public API must fit the current repository. Proposed minimal files (do not duplicate existing modules):

```text
BIRN/
  docs/
    BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md
    PLANT_PROTOCOL.md
    LITERATURE.md
    STATUS.md
    DECISIONS.md
  src/birn/plant/
    __init__.py
    units.py           # small exact transitions and pure functions
    delay.py           # history and interpolation
    cascade.py        # gamma memory / coupled transition
    graph.py          # typed ports, validation; add only when needed
    models.py         # small model compositions
  tests/
    test_plant_units.py
    test_plant_delay.py
    test_plant_cascade.py
    test_plant_gradients.py
    test_plant_causality.py
  configs/plant/
    pilot.yaml
  benchmarks/plant/
    run.py
  examples/
    plant_memory.py
```

Use the existing training/readout/metrics modules. Do not replace functioning core solvers or add a duplicate benchmark framework. Avoid heavy external libraries for basic SSM/GRU controls if existing implementations suffice; record implementation provenance. Maintain serialization compatibility and safe configuration loading. For actual graphs, validate port names, shape, units/mode, connectivity, unsupported cycles, fan-out and source/sink accounting before simulation.

## 6. Training and numerical efficiency

Let $H_\theta$ be the design matrix obtained from the dynamical features on training samples after washout, and $Y$ the corresponding targets. For a ridge readout,

$$W^*(\theta)=\arg\min_W \|H_\theta W-Y\|_F^2+\lambda\|W\|_F^2.$$

Solve the regularized least squares problem with a stable linear solve, augmented QR, or SVD as needed. Do not compute an explicit inverse. Handle intercept consistently (center training features/targets or use an unpenalized bias column with valid rank assumptions). Log conditioning and regularization. Fit all transforms and readout using training rows only. Never re-fit readout on validation/test targets.

For variable projection, optimize $\theta$ on the reduced objective using differentiable solves or the envelope theorem when the readout is the exact minimizer of the same differentiable objective and regularity holds. If optimizing a different validation objective through a training solve, differentiate through that solve; the envelope shortcut is not generally valid. Readout-only, joint Adam/AdamW, and variable-projection runs must be explicitly distinguished. Give comparable linear-readout controls access to the same optimization method and search budgets. Log nonlinear and linear parameter counts separately.

For nonlinear transitions, parameterize positive $k$ with softplus or bounded logistic transform and use physically valid initial states. Prefer time constants and dimensionless rate groups where appropriate. Avoid saturating parameters by initializing in useful ranges. Report gradient norm, nonfinite failures, solver evaluations and tolerances, stiffness, feature rank, parameter bounds and active constraints. Do not silently clip concentrations to hide numerical failures; reduce step size, choose a suitable solver or reformulate. Gradient clipping for optimization may be used if prespecified and applied fairly.

Performance priorities: exact transitions, `scan` rather than Python loops, batch vectorization, avoid retracing or recompiling per sample, reuse constant operators, profile matrix exponentials and readout solves, separate compile time from execution, record device synchronization. Compare the exact update to a numerical ODE with the same equations to isolate implementation speedup from architecture differences. Benchmark both end-to-end fitting and inference/rollout at equal sequence and batch sizes. No guaranteed speedup is assumed.

## 7. Benchmark protocol and decision criteria

### 7.1 Required task definitions

Reuse the existing frozen benchmark protocol when possible. Where a new task is needed, record its mathematical definition, random generator, seed, noise, sequence length, washout, time convention, split, metrics and allowed inputs in `docs/PLANT_PROTOCOL.md` **before** the first held-out evaluation. Do not merge results from different task variants without labeling them.

| Task | Purpose | Primary metric | Critical controls |
|---|---|---|---|
| XOR and Friedman | Nonlinearity without temporal memory | Accuracy and R² respectively | Linear readout, MLP, original BIRN, Neural ODE |
| Delay recall (lags 1, 3, 5, 10, 20, 30) | Memory and residence-time response | NRMSE per lag; memory capacity | Exact tapped delay, gamma filter, diagonal SSM, ESN |
| Delayed product | Nonlinear interaction of past and present | NRMSE | Lag-product oracle, delay+MLP, bilinear unit |
| NARMA-10 and -30 | Coupled nonlinear recurrent dynamics | NRMSE | NARX/product, GRU/LSTM, ESN, SSM, delay+MLP |
| Multi-timescale driven system | Fading-memory kernels | NRMSE and impulse response error | Parallel exponentials and linear SSM |
| Switch-and-hold memory | Adaptive forgetting | Recall error and response time | Fixed and gated SSM, GRU, LTC/CfC |
| Irregularly sampled ODE | Continuous-time behavior | Prediction error at observed times | Neural ODE, exact SSM, LTC/CfC, time-aware GRU |
| Known reaction-transport system | Conservation and parameter recovery | State errors, conservation residual, parameter uncertainty | Mechanistic fit, monolithic CRN, UDE-style model |
| Mackey–Glass / Lorenz (optional) | Long-horizon dynamical forecasts | Rollout error and statistics | Strong existing sequence baselines |

Example synthetic task definitions (only use if existing task is absent; freeze the exact variant):

- Delay recall: independently sampled bounded input, $y_j=u_{j-d}$, with sufficient washout for maximum lag. The exact tapped-delay baseline should have numerical-zero error if timestamps and indexing match. Do not present success here as beating a trivial oracle. Compare memory-efficient approximations under identical stored-history budget and distinguish known lag from learned unknown lag.
- Delayed product: $y_j=u_j u_{j-d}$ with nonnegative bounded input. Compare an explicit product readout. Add a variant with multiple delays and a nonlinear feedback term to study recurrence separately.
- NARMA-10: common formulation $y_{j+1}=0.3y_j+0.05y_j\sum_{i=0}^{9}y_{j-i}+1.5u_{j-9}u_j+0.1$, with input drawn uniformly from $[0,0.5]$. Check the existing generator and preserve its indexing, initial conditions and divergence policy. NARMA-30 formulations differ; document the exact stable generator rather than assuming all variants are equivalent. Report if sequences diverge; do not selectively discard difficult runs.
- Switch-and-hold: a control channel indicates when to write a bounded input into memory or retain an earlier value; targets are defined by the deterministic write/hold rule. Ensure control timing is observable to all models. Use an exact switching integrator as an oracle, not only learned competitors.
- Irregular sampling: generate continuous input and target dynamics from a known reference with irregular timestamps. Give every model the same causal observations and time increments. Separate missing observations from known future controls. Report extrapolation to intervals outside the training range.

For general memory analysis report impulse and step response, effective decay scales, singular values of state-feature covariance, recall curves, and (if used) memory capacity computed as summed held-out squared correlations across explicitly defined lags. Do not equate memory capacity with accuracy on arbitrary nonlinear sequences.

### 7.2 Baseline hierarchy

Tier 0 (mandatory): persistence, mean/trend where applicable, linear lag regression, exact known-delay oracle (diagnostic), lag-product polynomial regression, delay+MLP, diagonal linear SSM, gamma memory, original BIRN, ESN, GRU and MLP. Tier 1: LSTM, small selective/gated SSM, LTC/CfC, generic Neural ODE, monolithic matched CRN, and mechanistic fit for physical tasks. Tier 2: full S4/Mamba or published RNCRN implementation if warranted, compatible, and licensed. A small selective SSM must be called that, not Mamba, unless it implements the published architecture. Published RNCRN comparisons require an accurate implementation or reproduction; a monolithic internal CRN is not necessarily the published RNCRN.

Compare along three axes separately: matched trainable parameter count (including encoder/readout), matched latent state and stored-history size, and matched wall-clock or optimization budget. It may not be possible to match all simultaneously; report actual counts and Pareto curves rather than hiding mismatches. Match information access, train/validation data, normalization, target timing, early stopping and hyperparameter trial budget. Allow appropriate optimizers for each model with comparable search effort; also run a common optimizer control to isolate optimization effects. Fixed reservoirs and end-to-end training are distinct settings.

### 7.3 Splits, leakage and uncertainty

For synthetic tasks, generate independent training, validation and test trajectories with disjoint random seeds. Never randomly split overlapping windows from the same trajectory across folds. Fit scalers, readout, feature selection and initialization choices on training data; use validation for hyperparameters. Keep held-out test untouched until configuration freeze. For forecasting, separate one-step teacher-forced results from autonomous rollouts, and state which future exogenous inputs are known. A pure delay buffer must not read beyond the observation time. Test with an input perturbation after time $t$ and assert predictions up to $t$ do not change.

Use at least three paired seeds for pilots and at least five for confirmatory runs, preferably more if variation is large. Pair data and seed schedules across methods. Report individual seeds, mean/median, standard deviation, and paired confidence intervals where sample size permits; use trajectory-level bootstrap rather than treating correlated time samples as independent. Distinguish statistical uncertainty from practical relevance. If multiple configurations are screened, identify exploratory findings and confirm on an untouched configuration/seed set.

Define NRMSE consistently, e.g. $\sqrt{\operatorname{mean}((y-\hat y)^2)}/\operatorname{std}(y)$ on the stated evaluation set with zero-variance handling; verify existing benchmark normalization before using it. Report raw RMSE as well. For CE use absolute percentage-point error, and for retention report percentage points of normalized capacity or the exact prior convention; do not mix relative percent with percentage points.

### 7.4 Ablation matrix

| Variant | Scientific question |
|---|---|
| Fixed vs learned delay | Does learning a residence time add value? |
| Pure delay vs gamma cascade vs parallel CSTR | Which memory kernel matches the task? |
| Fixed vs trained CSTR rates | Does adapting fading memory help? |
| Linear readout vs MLP, with no reaction | Is improvement from the output nonlinearity? |
| Reaction vs explicit lag products vs generic bilinear map | Does chemical structure add value beyond multiplication? |
| Full kinetic reaction vs weak-reaction approximation | Is finite-rate dynamics needed? |
| Fixed vs adaptive valve | Does conditional retention help? |
| Adaptive valve vs identical gated recurrence | Does process representation itself change performance? (Expect mathematical equivalence when equations match.) |
| Recycle absent vs present | Does feedback add useful information or instability? |
| Original compartment graph vs monolithic CRN | Does modularity improve optimization/transfer rather than expressivity? |
| Exact vs numerical transition for identical equations | How much runtime overhead is avoidable? |
| Joint Adam vs closed-form readout vs VarPro | Are improvements architectural or optimization-driven? |
| Small data and held-out task conditions | Is the proposed inductive bias useful for generalization? |

### 7.5 Numerical acceptance and performance gates

Proposed defaults below are **decision rules to preregister**, not measured outcomes. Adjust once during Phase 0 based on hardware, existing solver tolerances and pilot training/validation evidence; record changes before held-out tests.

- Analytic primitive tests in float64: `atol=1e-9`, `rtol=1e-7` for normalized moderate-scale examples, or stricter existing tolerances. Compare extreme regimes using scale-aware error, not an impossible uniform absolute tolerance.
- Closed-system moiety conservation and open-system balance residual ≤1e-8 relative to a documented inventory/throughput scale; analytical routing should approach floating-point precision. No meaningful negative concentrations (tolerate roundoff only under documented tolerance). No NaN or Inf in valid test domain. Reject invalid volumes, flows, time increments, or topology explicitly.
- Automatic gradients vs central finite differences: relative error ≤1e-5 for smooth nondegenerate cases with a step-size sweep; use absolute tolerance for near-zero gradients. Avoid delay interpolation knots and separately test one-sided behavior. Test gradients through linear solve and matrix exponential.
- Exact CSTR limits: zero flow leaves state unchanged; large rate moves toward inlet; split steps equal a full step with constant input/rate. Cascade exact update matches simultaneous analytical or high-accuracy numerical reference; verify RTD mean, variance, normalization and nonnegative response.
- Causality: zero tolerance for future information access, test-target readout fitting, or leakage across groups. All core tests and existing regression tests pass.
- Performance goal: seek at least 5× speedup versus numerical BIRN with the same equations and a training-time ratio ≤5× versus matched GRU for the small sequence pilot. These are engineering targets, not guaranteed requirements for every task; if missed, profile once and record the bottleneck before adding model complexity.
- Scientific go/no-go for generic extension: predefine one primary temporal task family and a practical improvement threshold (suggest 10% relative error reduction against the strongest matched non-oracle baseline, or comparable error with materially lower data/compute). Require consistent paired results over ≥5 seeds and report uncertainty. A tie can justify further work only if a measured constraint, transfer, interpretability, or resource benefit is demonstrated. Do not move the target to whichever task happens to win after testing.
- If no meaningful advantage survives delay+MLP, gamma memory, matched SSM and GRU controls after the planned budget, stop broad architecture claims. Publish or document the negative result and consider narrower uses. Do not start battery experiments solely to look for a favorable result.

## 8. Phased execution plan

| Phase | Scope | Deliverable and exit gate |
|---|---|---|
| 0 — Audit & preregister | Inspect repository, reproduce existing smoke tests, audit tubular work and literature, freeze pilot configs and budget. | Spanish audit; English protocol and decision log; no destructive changes. |
| 1 — Exact primitives | Reuse or implement mixer/splitter, exact CSTR and bank, integer/fractional delay, tanks-in-series, analytic batch activation, existing ridge readout. | Tests above, small example, backward compatibility, actual test summary. **Stop for review here.** |
| 2 — Trainable memory | Compare learned vs fixed time constants, total residence time and taps; match gamma, delay and SSM controls. | Recall curves, RTD plots, runtime, parameter recovery, frozen pilot results. |
| 3 — Hybrid interaction | Delay+CSTR+nonlinear reaction; compare product and delay+MLP controls. | Delayed product and NARMA results, ablation, exact vs ODE profiling. |
| 4 — Adaptive retention | Gated CSTR, matched gating baseline, sparse delayed recycle; optional selective transfer. | Switch-and-hold, stability, extrapolation, causal tests. |
| 5 — Confirmatory generic benchmark | Frozen task family, matched budgets, >=5 seeds, small-data/irregular-time tests. | Accuracy–compute Pareto plots, uncertainty, negative results, go/no-go. |
| 6 — Physical/electrochemical study | Known-mechanism synthetic task first; then approved real battery data only if justified. | Mechanistic recovery or clear predictive result, grouped uncertainty, evidence limits. |
| 7 — Optional topology search and release | Small search over unit types/connectivity, transfer tests, documentation, IP/license review. | Reproducible code and benchmark report; release only with human approval. |

### Phase 0 checklist

- [ ] Read existing documentation and identify authoritative current status.
- [ ] Confirm environment and Git status; do not change unrelated files.
- [ ] Inventory existing CSTR, PFR/tubular, reaction, graph, readout and benchmark implementations.
- [ ] Identify exact run configs behind December 9 reported metrics; reproduce a small representative smoke test.
- [ ] Decide which new units are genuinely missing; propose minimal patch paths.
- [ ] Record literature overlap (especially difflow, gamma memory, SSM and RNCRN) and open questions.
- [ ] Freeze benchmark timing, metrics, splits, seed schedule, primary outcome and compute budget.
- [ ] Report to Carlos in Spanish before substantial changes.

### Phase 1 checklist

- [ ] Add only missing exact primitives using existing conventions.
- [ ] Unit tests for shapes, edge cases, causality, gradients, conservation and reference equivalence.
- [ ] Re-run existing tests; record pre-existing failures distinctly.
- [ ] Provide a minimal reproducible memory example with English labels and configuration.
- [ ] Profile one CPU smoke run; do not launch full hyperparameter searches.
- [ ] Update `docs/STATUS.md` and `docs/DECISIONS.md` with actual results, files changed, unresolved risks.
- [ ] Stop and report; no remote push unless Carlos authorizes it.

### Budget defaults

Use these proposed limits only after confirming available resources: smoke test ≤10 minutes CPU; first pilot ≤2 CPU-hours total with 3 seeds and small model sizes; extended pilot ≤8 CPU-hours after review; full confirmatory CPU/GPU/HPC budget requires explicit approval. Count total search and failed-run costs, not just the best model's final training. If a run exceeds its time/memory limit, preserve diagnostics and stop rather than automatically scaling hardware. Never assume access to paid cloud or TAMU HPC allocations.

## 9. Later electrochemical application

Do not abandon the battery research context; separate it from the generic architecture experiment. The original 23-cell study suggests that measurement noise and cell-to-cell variation can dominate the observable CE signal. A model architecture cannot solve an identifiability problem by itself.

### 9.1 Synthetic physical validation first

Construct a small known reaction-transport degradation generator with explicit lithium inventory, parasitic consumption and accessible/inactive lithium pools. Example bookkeeping only (not a validated electrochemical mechanism):

$$\dot L_{act}=-r_{SEI}-r_{iso}+r_{rec},\quad \dot L_{inactive}=r_{iso}-r_{rec},\quad \dot L_{SEI}=r_{SEI}.$$

These equations are appropriate only for a chosen closed total lithium inventory; actual full-cell charge/discharge transport, plating/stripping, SEI composition, and external boundaries require a complete balance. Use nonnegative rates, physically meaningful observations and current/temperature controls. Generate independent trajectories, vary protocols, add realistic noise, and test whether inferred states or rates are recoverable. Compare a correctly specified mechanistic fit (an oracle when the generating law is supplied), a misspecified mechanistic baseline, GRU, constrained SSM, original BIRN-Physics and BIRN-Plant. If several mechanisms fit CE equally well, report non-identifiability rather than selecting one by appearance. Include interventions or extra observables that distinguish hypotheses. Keep synthetic and real evidence separate.

### 9.2 Real battery data (conditional)

Re-audit Stanford/Sakuu record [OSF 5dqwg](https://osf.io/5dqwg/) and dataset publication [DOI 10.1016/j.dib.2025.111787](https://doi.org/10.1016/j.dib.2025.111787) (the latter was identified by the internal results file; verify identity). Confirm license, raw files, unit conventions, protocol definitions, actual cell/group assignments and discrepancy log. Do not redistribute raw files unless permitted. Use the existing parser rather than silently replacing it. Distinguish full-cell CE $Q_{dis}/Q_{ch}$ from Li plating/stripping CE $Q_{strip}/Q_{plate}$; define the cycle window. Do not silently cap values above 100%. Twenty-cycle accumulated CE is $\sum Q_{dis}/\sum Q_{ch}$ over an explicitly trailing window when used as a causal feature; a centered window uses future data and is unsuitable for online forecasting.

Possible features: early capacity and CE, voltage curve descriptors, charge/CV duration, rest voltage, current, measured temperature, protocol variables and elapsed time, only when recorded and available before the forecast origin. Investigate the observed daily periodicity with measured temperature, timestamps, channel and equipment metadata if available; do not label ambient temperature as the cause without evidence. Document uncertainty in the noise model. Evaluate raw and prespecified smoothed/accumulated targets separately, with appropriate latency and denominator handling.

Split by entire cell and by held-out protocol/design, not by cycles. With only 23 cells, nested group validation and cell-level uncertainty are essential. Use historical windows K=10/20/50 cycles and horizons H=10/25/50 only when data supports them; freeze definitions before evaluation. Report forecast coverage, cell-macro MAE/RMSE, long-horizon behavior, knee prediction if defined a priori, calibration, and failed extrapolation. Compare persistence, mean curve by allowed training group, simple parametric degradation trend, voltage-feature regression, GRU, constrained SSM and mechanistic model. Distinguish known future operating controls from unknown outcomes. Do not condition on end-of-life normalization or test-cell future capacities.

Use internal kMC SEI reaction counters, inactive Li and morphology or Li–SPAN DFN/PINN context only as optional controlled validation with Carlos's approval; do not expose unpublished data, model parameters or research findings in a public repository. A CE fit alone cannot establish SEI kinetics, Li isolation or unique reaction pathways.

## 10. Optional architecture evolution

After Phase 5, compare a fixed graph with a small library of interchangeable primitives. Use outer-loop selection or bounded soft routing, not an uncontrolled search. A candidate objective is validation error plus penalties for trainable parameters, stored state, runtime and physically meaningful residuals:

$$J=\mathcal L_{val}+\lambda_p N_{param}+\lambda_s N_{state}+\lambda_c C_{compute}+\lambda_b R_{balance}.$$

Balance penalty applies only to a physical model with defined conservation; do not double count the constraint if enforced exactly. Tune weights on validation only or report a Pareto frontier. In physical mode gate flows through conservative splitters; removing a unit must account for its stored mass. Duplication should partition inventory and volume or explicitly copy only signal states. Use identical outer-search budgets for generic architectural controls. Include search cost and number of trials in final reports. Do not call topology search biological evolution unless actual population dynamics are explicitly modeled. Optional extensions include autocatalysis, reversible switches, energy balances, spatial reaction-diffusion and thermodynamically consistent electrochemical transport; they are not first-stage requirements.

## 11. Reproducibility, workflow and handoff

Use the current environment and Git conventions. Example commands for Windows Anaconda Prompt (replace placeholders with audited values; do not create a new environment or repository unless specifically needed and approved):

```bat
conda env list
conda activate birn
cd /d C:\path\to\existing\BIRN
git status --short --branch
git branch --show-current
python --version
python -c "import jax; print(jax.__version__); print(jax.devices())"
python -m pytest -q
```

After inspecting the workspace and preserving uncommitted changes, create a branch if appropriate and approved under existing conventions:

```bat
git switch -c feat/plant-units
REM Implement only the scoped, reviewed changes.
python -m pytest -q
git diff --stat
git diff
REM Stage explicit reviewed files, not an indiscriminate git add .
git status --short
```

Use English commit messages, e.g. `feat: add exact process memory primitives` and `test: verify causal delay and cascade gradients`. Never claim a commit exists before executing and checking it. Do not use `git reset --hard`, `git clean -fd`, force push, or overwrite working files. Use GitHub only for the existing confirmed BIRN repository and push only after Carlos authorizes it. On Linux/cloud use equivalent commands with the actual path and environment. Never print credentials or copy private files to a remote runner without authorization.

Each run should have a machine-readable manifest containing run ID, Git commit or dirty diff hash, config hash, task version, seed, split ID, data checksum/provenance, model type, trainable/frozen parameter counts, actual state and buffer sizes, optimizer/readout method, solver/time-step settings, dtype, device and software versions, compile/train/inference times, peak memory where available, metrics, failures and status. Save predictions and raw metrics separately from derived plots. Keep large artifacts out of Git according to existing `.gitignore` rules. Provide a single documented reproduction command using actual paths discovered in the audit.

Proposed plot set: impulse/step response and RTD; delay error versus lag; NARMA error across model sizes; matched parameter/state/runtime Pareto curves; learning curves; seed-level ablation plots; fitted effective time constants and variability; conservation and numerical error traces for physical tasks. Label exploratory versus confirmatory runs. All plots and captions in English.

## 12. Publication and project decisions

Possible research titles (not established novelty or reserved names):

- *Differentiable Chemical Process Networks: Unit-Operation Inductive Biases for Dynamical Learning*
- *Residence-Time Distributions as Structured Memory in Differentiable Reaction–Transport Networks*
- *A Controlled Benchmark of Process-Inspired Learning Architectures Against State-Space and Recurrent Models*

Use `BIRN-Plant` as a working module name; alternatives include `Process-Inspired Dynamical Networks` or `Reaction–Transport Memory Networks`. Check collisions before distribution. Keep BIRN branding and repository continuity for now. If performance is negative, frame the study around conditions under which process-inspired biases help or fail. Software usability, exact physical balances, diagnostic transfer or an accurate benchmark may be worthwhile independently of broad predictive superiority; publication still requires sufficient scientific contribution and peer review.

Before a manuscript, complete full-text review of closest precedents, verify all metadata and code/data licenses, repeat confirmatory experiments, identify limitations, and obtain approval for authorship and release. Carlos and Prof. Balbuena must review contributions and institutional obligations. No coauthor endorsement, public license, or result is implied by this draft.

## 13. First agent message and stop condition

Use this document as the starting instruction for Fable 5.2. The agent's first response to Carlos should be in Spanish and contain:

1. Actual repository/environment status and baseline test outcome (or precise blocker).
2. What has already been implemented, particularly the ongoing tubular study, and what should not be duplicated.
3. The most important overlap with prior art and what would constitute a real new result.
4. The smallest Phase 0/1 implementation plan, specific files, validation criteria and CPU budget.
5. Any decision requiring Carlos's approval.

Proceed with the scoped audit and small exact-unit work only when authorized. At the end of Phase 1 report actual tests, failures, modified files, commits if any, and a reproduction command. Stop for review before expanding to trainable hybrids, topology search or battery runs.

**Scientific principle:** The goal is not to prove that a chemical plant is a better neural network. The goal is to determine, with controls capable of disproving the hypothesis, when chemical-process structure is a useful computational inductive bias and when simpler existing models are preferable.
