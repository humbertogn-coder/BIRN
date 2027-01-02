# Roadmap

Indicative plan derived from `docs/PROJECT_MASTER.md` §10. A phase is complete only when
its acceptance gate passes with recorded evidence in `docs/STATUS.md`. Legend:
`[x]` done and verified, `[~]` partially done, `[ ]` not started.

## Phase 0 — Setup and prior art

- [x] Repository skeleton, master spec at `docs/PROJECT_MASTER.md`, `AGENTS.md`, README
- [x] Packaging (`pyproject.toml`), `environment.yml`, `.gitignore`, CI workflow (green on the scaffold commit on `main`, 2026-12-10; not yet run on the full code)
- [x] Decision log, status, roadmap
- [~] `docs/LITERATURE.md` — external search of 2026-12-10 recorded as second-hand evidence;
      no source opened by a project member yet (D-0035)
- [ ] Prior-art search (RNCRN, CRNN, ChemReservoir, coupled CSTR computing, graph neural ODEs,
      LTC/CfC, NEAT/pruning) with query log
- [ ] Public data inventory: Stanford/Sakuu Li-metal (OSF 5DQWG) licence, schema, CE fields
- [x] Private GitHub repository `BIRN` under Carlos's account; all branches pushed 2026-12-10
- [x] Clean CPU install confirmed on Carlos's Windows/Anaconda machine (2026-12-08)

**Gate:** confirmed workspace/remote, clean CPU environment, verified references and public
data provenance; no unauthorized publication.

## Phase 1 — Mathematical core (minimum prototype)

- [x] Stoichiometry with separate reactant orders and product coefficients; conservation laws
- [x] Mass-action kinetics with positive parameterization; zero-safe derivatives
- [x] Batch, constant-volume CSTR, compartments with passive and directed transport
- [x] Topology builders: none, chain, ring, star, complete
- [x] Fixed-step RK4 and Diffrax adaptive solvers (Tsit5, Dopri5, Kvaerno5)
- [x] Reference motifs: `A -> B`, `A + B -> P`, four-species memory motif, linear ablation
- [x] Tests: analytic solutions, CSTR transient, unequal-volume exchange, conservation,
      open-system accounting, finite-difference and analytic gradients
- [x] Reproducible example with run manifest
- [ ] Unequal-volume *flow* between tanks (tanks-in-series convection) — deferred
- [ ] Additional kinetics (Michaelis–Menten, Hill, inhibition, Arrhenius) with tests
- [x] Fresh install + tests + example on Carlos's Windows machine (Python 3.12; 61/63 metrics bit-identical to Linux)

**Gate:** analytic errors and conservation within predeclared tolerances; FD gradients
agree; no unexplained negative states; tests and example pass on a fresh install.

**Gate status (2026-12-08):** met on Linux (fresh clone, Python 3.12 and 3.13) and on native
Windows 11 (Python 3.12); results in `docs/STATUS.md`.

## Phase 2 — Trainable fixed networks

- [x] Input encoding (nonnegative initial/feed concentrations, signed split helper), linear readout
- [x] Training loop (Optax AdamW, clipping, validation selection, failure flag), configs, seeds, manifests
- [x] Static nonlinear tasks (XOR checkerboard, Friedman #1) and temporal tasks (delay-3, NARMA-10)
- [x] Baselines: trivial, logistic/ridge, ridge on lags, MLP, GRU (parameter-matched and larger)
- [x] Frozen pilot `phase2-pilot-v1` run and documented (`docs/STATUS.md`)
- [ ] Estimator-style `ReactorNetwork` API (`fit`/`predict`/`forecast`) — deferred (D-0024)

**Gate:** held-out performance exceeds a trivial baseline on at least one nonlinear and one
temporal task. **Status (2026-12-08): passed** on all four tasks; BIRN remains well below
MLP/GRU and below lag regression on temporal tasks.

## Phase 3 — Topology and matched-budget comparison

- [x] Single vs compartmental (N = 1, 4, 8), disconnected control, unstructured monolithic CRN
- [x] Topologies (none, chain, ring, complete) and rate-initialization ranges (reservoir screening)
- [x] Fixed (reservoir) vs trained kinetics; concentration-scale ablation; 2× budget check
- [x] Neural ODE baseline; equivalence compartments ↔ monolithic network (proof + test)
- [ ] Batch vs CSTR comparison for static tasks — not applicable to the current static model; deferred
- [ ] Learned topology (trainable edge masks) — deferred

**Gate:** matched-budget comparison with error, cost and seed variability; explain where
compartmentalization helps or fails. **Status (2026-12-08): met** — see `docs/STATUS.md`.

## Phase 3b — Quick fixes (2026-12-09)

- [x] Variable-projection training (closed-form readout) — large improvement (D-0029)
- [x] Inputs into all species — no clear effect once training is fixed
- [x] Fair re-comparison `phase3c-fair-v1`: closed-form readout for every model — BIRN ≈ Neural ODE,
      > MLP-16 (Friedman, at noise ceiling); > GRU-4 but ≪ GRU-16 (NARMA-10)

## Phase 4 — Coulombic-efficiency benchmark

- [x] Public Li-metal data obtained (manual download), manifest with checksums, audit script and report
- [~] Licence: data article is CC BY-NC 4.0; OSF record licence not read (no redistribution)
- [x] Target definition approved (D-0031): capacity retention + smoothed inefficiency
- [x] Grouped splits, leakage tests, baselines and BIRN-Physics on real data
      (`phase4b-sakuu-forecast-v1`): BIRN-Physics not distinguishable from the best baseline
- [ ] Use the voltage/current time series (currently unused) as observables
- [x] 4a: BIRN-Physics go/no-go on synthetic cells — draft superseded by `aging-physics-v1`
      (D-0039)

## Phase 5 — Scientific extensions

- [ ] BIRN-Physics, approved kMC auxiliary states, pruning, duplication (separate experiments)

## Phase 6 — Library and dissemination

- [x] Local candidate 0.1.0rc2: `birn.lab`, lessons 1–8, documentation, wheel (D-0057, D-0058)
- [x] Library tests and lessons confirmed on Windows (2027-01-01)
- [ ] Licence, authorship and publication decisions (`docs/RELEASE_CHECKLIST.md`)
- [x] Lesson 7, identifiability (D-0059)
- [x] Trained parameters of signal graphs with intervals, lesson 8 (D-0060)
- [ ] Optional: rate constants of physical graphs from concentration readings

## Phase 7 — Optional future research

- [ ] PFR, fed-batch, stochastic kinetics, temperature, population dynamics, Li–SPAN

## BIRN-Plant extension (specification: `docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md`)

- [x] Plant Phase 0 — audit of the repository and of the earlier tubular work, literature
      overlap recorded, conventions and gates in `docs/PLANT_PROTOCOL.md` (2026-12-10)
- [x] Plant Phase 1 — exact primitives in `birn.plant` (mixed tank and bank, causal
      interpolated delay, tanks in series with exact transition and residence-time density,
      second-order batch map, mixer/splitter/separator), tests, example, CPU timing
      (2026-12-10). **Stop for review.**
- [x] Approval of the Phase 2 proposal and primary outcome by Carlos (2026-12-10)
- [x] Plant Phase 2 — `plant-phase2-memory-v1`: calibration done; tanks in series lose to the
      discrete gamma memory; tank bank ≡ diagonal state-space model (`docs/PLANT_RESULTS.md`)
- [x] Plant Phase 3 — `plant-phase3-hybrid-v1`: **decision rule not met; broad claim dropped**
      (D-0038)
- [ ] Plant Phases 4–7 — not started and not justified by the Phase 3 outcome; a new,
      narrower, pre-registered question would be needed (for example parameter efficiency of
      delay-plus-product models on tasks without built-in product structure)

## Ageing physics study (`docs/AGING_PROTOCOL.md`)

- [x] Generator with known mechanisms, seven models, fitting, tests, calibration on separate
      cells, frozen protocol and decision rules (2026-12-11, D-0039)
- [x] Run `aging-physics-v1` and report (`docs/AGING_RESULTS.md`, D-0040): rate-law knowledge
      gives a real advantage; BIRN-Physics only for extrapolation with enough data
- [ ] Possible follow-up (new pre-registered experiment): noise-scaled likelihood, temperature
      steps within cells, mis-specified generators

## Interrogation, batch design (`docs/INTERROGATION_PROTOCOL.md`)

- [x] Phase 0: virtual batteries (known, partially known, unknown mechanisms), hypothesis
      family, relaxed BIRN-Physics, batch designs, noise estimated from data, calibration on
      separate worlds, frozen protocol (2026-12-11, D-0041)
- [x] Phase 1: batch comparison of constant, random and information-based designs
      (`docs/INTERROGATION_RESULTS.md`, D-0042): advantage only with correct models
- [ ] Adaptive phase — not justified by the stop rule (Q2 not supported)
- [ ] Possible follow-up (Carlos's decision): designs for model criticism, open hypothesis
      family, richer observables

## Model criticism on PyBaMM (`docs/CRITICISM_PROTOCOL.md`)

- [x] PyBaMM DFN ground truth (SEI, plating, cracking worlds), SEI-only textbook model,
      relaxed network, extension library, voltage-curve diagnostics, designs, frozen
      protocol (D-0043)
- [x] Evaluation (`docs/CRITICISM_RESULTS.md`, D-0044): temperature variation within a cell
      is what detects missing mechanisms; no registered advantage for criticism design,
      diagnostics or relaxed extrapolation (ceiling)
- [ ] Possible follow-up (Carlos's decision): dose-response with weaker mechanisms;
      observables that separate plating from cracking; real data

## BIRN-Hybrid (`docs/HYBRID_PROTOCOL.md`)

- [x] First execution: chemical activation, interaction and residual layers with exact
      equivalence tests, controls, 13 synthetic problems, frozen protocol (D-0045)
- [x] Results (`docs/HYBRID_RESULTS.md`, D-0046): no hypothesis supported; stop rule applied
- [ ] Group 3 (real data), variant D, variant E and group 4 — not justified by the rule

## Hybrid forecasting on PyBaMM (`docs/FORECAST_PROTOCOL.md`)

- [x] Fleet generator (PyBaMM DFN, OKane2022, all mechanisms), 10 forecasting models and a
      hybrid ensemble, leakage tests, validation tuning, frozen protocol (D-0047)
- [x] Results (`docs/FORECAST_RESULTS.md`, D-0048): F2, F3, F5 supported; F1, F4 not
- [x] `forecast-v2` (`docs/FORECAST_V2_PROTOCOL.md`, `docs/FORECAST_V2_RESULTS.md`, D-0049,
      D-0050): development on v1 cells, frozen hybrid+GRU ensemble, confirmation on 80 fresh
      cells (better in range; no out-of-range gain; data efficiency replicated)
- [ ] Possible follow-up (Carlos's decision): porosity/resistance state in the physics,
      calibrated uncertainty, more informative early measurements, measured cells

## BIRN-Physarum (`docs/PHYSARUM_PROTOCOL.md`)

- [x] Fixed and adaptive transport, numerical validation, reset experiment, association and
      switching tasks, matched controls (D-0051, D-0052): no advantage
- [ ] P3-P5 and electrochemical applications: stopped by the frozen rule
- [ ] Verify `docs/PHYSARUM_LITERATURE.md` at the sources (needs web access)
- [ ] Optional, Carlos's decision: structural damage and recovery (H5)

## Structural recovery (`docs/SELF_REPAIR_PROTOCOL.md`)

- [x] Damage, local repair rules, conventional controls, confirmation with 10 seeds (D-0053, D-0054)
- [ ] Not run: ring and random topologies, edge-dropout and structured-damage training
- [ ] Optional, Carlos's decision: mask-aware readout (`docs/SELF_REPAIR_NEXT_STEPS.md`)

## Electrochemical reactors on measured cells (`docs/ELECTROCHEM_PROTOCOL.md`)

- [x] Pilot reproduced, trainable reactors, matched and neural controls, blind test (D-0055, D-0056)
- [ ] Carlos's decision: data with several discharge rates, pulses or rests; one early measured
      capacity as an input; time to cutoff
