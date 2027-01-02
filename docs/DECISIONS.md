# Decision log

Each entry records a choice that fixes or deviates from `docs/PROJECT_MASTER.md`.
Format: ID, date, status, decision, rationale, consequences. Newest entries at the bottom.

---

## D-0001 — Development workspace and delivery (2026-12-08, active)

**Decision.** Phase 0 and Phase 1 were developed in an isolated Linux cloud workspace
(`/home/claude/BIRN`, Python 3.13, 2 CPU cores, no GPU) because no local folder was
connected to the session and no GitHub account was linked. The repository is delivered to
the project lead as a Git bundle (full history) plus a source archive. No remote is
configured.

**Rationale.** The master spec allows local or cloud execution; nothing was pushed or
published.

**Consequences.** Carlos creates the private `BIRN` GitHub repository and pushes from
Anaconda Prompt, or connects a local folder / GitHub so the agent can do it with explicit
authorization.

## D-0002 — Commit identity (2026-12-08, active)

**Decision.** Commits created by the AI agent use the agent identity
`Claude <noreply@anthropic.com>` with an AI co-author trailer. No commits under Carlos's or
Prof. Balbuena's identity were made.

**Rationale.** Transparent attribution of AI-assisted changes (master spec §9.3).

**Consequences.** Carlos may keep this history or squash/re-commit under his own identity
before the first push. AI assistance is not authorship.

## D-0003 — Python >= 3.12 instead of 3.11 (2026-12-08, active; deviation from §9.1)

**Decision.** `requires-python = ">=3.12"`; `environment.yml` uses `python=3.12`.

**Rationale.** Verified on 2026-12-08: `jax`/`jaxlib` 0.12.1 declare
`Requires-Python >=3.12`; `pip download` finds no `jaxlib==0.12.1` wheel for Python 3.11 on
`win_amd64`, but finds `jaxlib-0.12.1-cp312-cp312-win_amd64.whl`. Pinning Python 3.11 would
force an older JAX/Diffrax stack.

**Consequences.** The conda command in master §9.1 becomes `conda create -n birn python=3.12`.
Native Windows CPU installation must still be confirmed on Carlos's machine.

## D-0004 — Dependency bounds and verified versions (2026-12-08, active)

**Decision.** `pyproject.toml` brackets the versions actually tested
(`jax>=0.12,<0.13`, `diffrax>=0.7.2,<0.8`, `optax>=0.2.9,<0.3`, `numpy>=2,<3`,
`scipy>=1.13,<2`). `requirements-verified.txt` records the exact environment where the test
suite passed.

**Rationale.** Master §8 forbids unbounded dependencies; JAX makes breaking changes between
minor versions.

## D-0005 — Packaging (2026-12-08, active)

**Decision.** `src/` layout, `hatchling` build backend, classifier
`Private :: Do Not Upload` (PyPI rejects uploads carrying it).

**Rationale.** Standard, editable installs on Windows and Linux; protects against an
accidental public release before approval. Import name `birn`; PyPI name availability not
checked (no web access in this session).

## D-0006 — Continuous integration scope (2026-12-08, active)

**Decision.** GitHub Actions runs ruff + pytest on CPU for Ubuntu (py3.12, py3.13) and a
Windows py3.12 smoke job. No training or benchmarks in CI.

**Consequences.** The workflow has not run yet (no remote). First push will exercise it.

## D-0007 — Literature verification deferred (2026-12-08, open)

**Decision.** `docs/LITERATURE.md` lists the 14 starting references exactly as given in the
master spec, marked **unverified**.

**Rationale.** Web search and web fetch were not available in this session, so DOIs,
metadata and code repositories could not be checked or read. Nothing was added from memory.

**Consequences.** Literature verification and the prior-art search remain open Phase 0 items.

## D-0008 — No license or citation metadata yet (2026-12-08, active)

**Decision.** No `LICENSE` or `CITATION.cff`; `pyproject.toml` declares no license.

**Rationale.** Master §8/§9.3: license, IP (TAMU/TEES), authorship and release require the
researchers' approval.

---

## D-0009 — Amounts as the ODE state, fixed volumes (2026-12-08, active)

**Decision.** The integrated state is the amount array `n` with shape `(N, m)`;
concentrations are derived as `c = n / V`. Volumes are fixed (validated positive) in Phase 1.

**Rationale.** Transport fluxes then cancel exactly in the network sum, so conservation is
structural rather than an accuracy property, and unequal volumes need no special handling
(master spec §4.1).

**Consequences.** Variable-volume (fed-batch) and convective tank-to-tank flow require an
additional volume balance and are deferred.

## D-0010 — Physical-parameter core, parameterization outside (2026-12-08, active)

**Decision.** `NetworkParameters` holds physical, already-constrained values. The balances
never apply `softplus`; callers map raw values with `birn.positive` / `inverse_positive`.

**Rationale.** Keeps balances testable against physical values and lets Phase 2 choose
parameterizations (log, softplus with floor, bounded) without touching the physics.

## D-0011 — Separate reactant orders and product coefficients (2026-12-08, active)

**Decision.** `ReactionNetwork` stores `reactant_orders` and `product_coefficients`; the net
matrix is derived. Reactions with zero net effect are rejected; `R = 0` (inert species) is
allowed.

**Rationale.** Catalytic steps such as `A + M_fast -> P + M_fast` need the catalyst in the
rate law with zero net stoichiometry (master spec §4.2 motif).

## D-0012 — Zero-safe mass-action evaluation (2026-12-08, active)

**Decision.** Rates use `lax.integer_pow` over the static nonzero orders only (Python loop at
trace time). No clipping of states anywhere.

**Rationale.** `jnp.power(c, 0)` has a NaN derivative at `c = 0`; integer powers have finite
derivatives and finite rates for slightly negative overshoot. Tested at `c = 0` and `c < 0`.

**Consequences.** Trace cost grows with `R x m`; acceptable for small motifs. Revisit for
large learned reaction sets.

## D-0013 — Transport conventions (2026-12-08, active)

**Decision.** Passive membranes are unordered unique pairs with flux `g (c_i - c_j)`; directed
edges are ordered pairs with flux `g c_source`. Both may coexist as distinct mechanisms;
representing one physical process twice is the modeller's responsibility. Implemented with
scatter-add (`.at[].add`).

## D-0014 — Throughflow semantics (2026-12-08, active)

**Decision.** Each compartment may have external throughflow with `F_in = F_out = F_i`
(constant-volume CSTR). No volumetric flow between compartments in Phase 1.

## D-0015 — Solvers and failure behaviour (2026-12-08, active)

**Decision.** `SolverConfig(method=...)` with `rk4` (fixed substeps per output interval,
`lax.scan`) and Diffrax `tsit5` (default), `dopri5`, `kvaerno5` with PID control. Adaptive
failures raise by default (`throw=True`); `throw=False` returns `success=False`.

**Observation.** In the `A -> B` reference at `rtol=1e-10`, Kvaerno5 had a max error of
`5.4e-9` vs `~1e-11` for Tsit5/Dopri5, and ~19x the run time per solve (1.6 ms vs 0.085 ms after compilation). Within tolerance;
root-finder tolerances should be examined before Kvaerno5 is used for production work.

## D-0016 — No Equinox modules in the core yet (2026-12-08, active)

**Decision.** Static structure in frozen dataclasses (closed over by the vector field),
parameters in `NamedTuple` pytrees. Equinox is installed only as a Diffrax dependency.

**Rationale.** Fewer abstractions while the numerics are validated; revisit in Phase 2 if
serialization or the `ReactorNetwork` estimator API benefits from `eqx.Module`.

## D-0017 — Modules added beyond the master structure (2026-12-08, active)

**Decision.** `src/birn/motifs.py` (reference chemistries) and `src/birn/provenance.py`
(run manifests). `encoding.py`, `readout.py`, `network.py`, `training.py`, `metrics.py` are
not created until Phase 2 needs them.

## D-0018 — Precision policy (2026-12-08, active)

**Decision.** The library never enables float64 on import. Tests (`tests/conftest.py`) and
reference examples enable `jax_enable_x64` explicitly.

## D-0019 — Test corrections after the first run (2026-12-08, closed)

The first full run had 71 passed, 3 failed. All three were test-construction or
documentation errors, not engine errors; each was fixed with the justification below and
the predeclared tolerances were **not** loosened.

1. `positive(raw, floor)` was documented as strictly `> floor`. In float64,
   `1e-3 + softplus(-50)` rounds to `1e-3`. Docstring and test changed to `>= floor`.
2. RK4 observed-order test used 8/16/32 substeps (`h k` up to 0.375) and measured 4.23 and
   4.11 (pre-asymptotic, converging to 4 from above). The test now uses 16/32/64 substeps
   (`h k <= 0.19`); the band [3.8, 4.2] is unchanged.
3. CSTR steady-state check at `t = 30`: species B relaxes with rate `F/V = 0.25`, so the
   residual transient `e^{-7.5} = 5.5e-4` was exactly the observed gap (the analytic
   transient itself matched). Horizon extended to `t = 150`.

---

## D-0020 — Adaptive integration for training (2026-12-08, active)

**Decision.** `StaticReactorModel` and `SequenceReactorModel` integrate with Tsit5
(`rtol 1e-6`, `atol 1e-8`, `max_steps 4096`, `throw=False`); a failed solve yields NaN
outputs, which `birn.training.fit` records as a failure and stops on.

**Evidence.** In a validation-only calibration run (XOR, lr 0.03), fixed-step RK4
(`dt = 0.125`) produced a NaN loss at step 352. Rate constants stayed below ~10, but the
learned encoder raised the initial dose of `A` from 1.6 to 6.8, so the effective rate of the
catalytic step `k₄ A M_fast` reached ~56 and `dt·λ ≈ 7` exceeded the RK4 stability limit
(~2.8). With the same parameters Tsit5 gave finite results; RK4 already differed from it by
1.9e-2 before diverging.

**Consequences.** Training is slower: static ~44 ms/step vs ~15 ms with RK4; sequence
~80 ms/step (window 80, batch 8) vs ~50 ms with RK4 (window 150, batch 16). Fixed-step RK4
remains for transparent tests only. Bounded parameterizations that guarantee explicit
stability are a possible alternative, not implemented.

## D-0021 — Phase 2 model design (2026-12-08, active)

**Decision.** Inputs set the initial (static) or feed (sequence) concentration of species
`A` through a nonnegative linear encoder plus nonnegative bias; other species start at zero
and are not fed. Linear readout over all concentrations. No trainable initial state; volumes
fixed at 1; sequence flows trainable. Equations in `docs/MATHEMATICS.md` §8.

**Rationale.** Master spec §4.4: nonnegative encoding, weak shared readout so that the
reactor core's contribution is visible, linear-motif ablation with identical parameter count.

## D-0022 — Broadcasting bug in reference baselines (2026-12-08, closed)

**Problem.** scikit-learn `Ridge.predict` returned `(n,)` predictions that broadcast against
`(n, 1)` targets inside the metrics, yielding meaningless values (ridge on 10 lags: NRMSE
1.41 on the delay task, which it solves exactly). Detected from that implausible value
during the `phase2-pilot-v1` run, before any BIRN test result was seen.

**Fix.** All metrics now raise on shape mismatch (regression test added); reference
predictions are reshaped; `--part references` recomputed only the non-trained baselines
(commit `4f0e11d`). Trained-model metrics were unaffected: their outputs already had shape
`(n, 1)`. The experiment definition did not change.

## D-0023 — Baselines from existing libraries (2026-12-08, active)

**Decision.** Linear references use scikit-learn (`LogisticRegression`, `Ridge`); MLP and GRU
use Equinox modules, split into array pytrees so they share `birn.training.fit` with the
reactor models. They live in `birn.baselines` (tested) rather than `benchmarks/baselines/`.
`equinox` becomes a direct dependency; `scikit-learn` a dev dependency, imported lazily by
`birn.tasks.friedman1`.

## D-0024 — Estimator API deferred (2026-12-08, active)

**Decision.** The scikit-learn-like `ReactorNetwork` wrapper (master spec §8) is deferred;
Phase 2 delivers the functional core (`StaticReactorModel`, `SequenceReactorModel`, `fit`).

**Rationale.** The pilot showed that design choices that would be frozen into a public API
(solver, encoding, concentration scale, topology) are still open scientific questions.
Wrapping them now would create churn. Revisit after Phase 3.

---

## D-0025 — Multiple input species and input scale (2026-12-08, active)

**Decision.** `StaticReactorModel` and `SequenceReactorModel` accept `input_species` as one
name or a tuple (encoder shape `(n_inputs, N·k)`) and an `input_scale` that multiplies the
initial encoder range and bias. Defaults reproduce Phase 2 bit for bit (verified for seeds
0–2: parameters and outputs identical to commit `3136254`).

**Rationale.** Needed for the monolithic control (inputs into 4 of 16 species) and to test
the concentration-scale hypothesis from Phase 2.

## D-0026 — Monolithic control network design (2026-12-08, active)

**Decision.** `motifs.random_conversion_network(n, n_conversions, n_catalytic, seed)`: a
conversion ring over all species (every species produced and consumed), further random
first-order conversions, and random catalytic steps `X_i + X_c → X_j + X_c`. Phase 3 uses 16
species, 4 catalytic steps and a total number of reactions equal to BIRN's kinetic
parameter count (static 40 = 24 rates + 16 conductances; sequence 36 = 24 + 12), one fixed
structure seed.

**Rationale.** By the proposition in `docs/MATHEMATICS.md` §9 an equal-volume compartment
network *is* a structured monolithic network, so the informative control is an
*unstructured* network matched in states, reactions and number of nonlinear steps.
**Limitation:** a single random structure; structure variability is not sampled.

## D-0027 — Neural ODE baseline (2026-12-08, active)

**Decision.** Generic continuous-time baselines in `birn.baselines`: static
`z(0) = E x + b`, `dz/dt = MLP(z)`, `y = W z(T)`; sequence `dz/dt = MLP([z, u_n])` per
interval from `z = 0`. Tanh MLP of width 16, state 16 (matched to BIRN N = 4), same adaptive
solver policy. Parameter counts are larger than BIRN (737 static, 577 sequence vs 101/65)
and are reported. For the solver check, trained Equinox parameters are transplanted into the
check model's tree structure because the solver is static tree metadata.

## D-0028 — Resumable Phase 3 runs (2026-12-08, active)

**Problem.** The cloud machine restarted about one minute after `phase3-comparison-v1` was
launched (17:34 local), killing both processes after a single training run.

**Decision.** The Phase 3 script stores the parameters of every learning-rate-selection run
and skips already recorded runs with `--resume`; reference rows are not duplicated. The
experiment definition is unchanged. Tested by killing a smoke run after 12 runs and resuming
(31 expected rows, no duplicates). The full run was restarted from scratch at the resulting
commit; the partial results of the killed run were discarded.

## D-0029 — Variable projection as the default BIRN training procedure (2026-12-09, active)

**Decision.** Future BIRN experiments train kinetics/transport/flows/encoder by gradient
with the readout solved in closed form at every step (`docs/MATHEMATICS.md` §10), and refit
the readout on the training split with α chosen on validation.

**Evidence.** `phase3b-quickfix-v1`: Friedman #1 R² 0.722 → 0.953 and NARMA-10 NRMSE
0.684 → 0.498 at N = 4 (same data, states and budget).

**Consequences.** (1) Comparisons are only fair if every gradient-trained baseline also gets
a closed-form readout; Phase 3b did not do this. (2) Future protocols set a minimum ridge α
(validation chose α = 1e-8 in several runs, which made individual predictions sensitive to
solver tolerance, up to 8e-2, although metrics changed by ≤ 1.5e-4). (3) Training time per
step rises because validation refits the readout on the full training split.

## D-0030 — Feature interfaces for baselines (2026-12-09, active)

**Decision.** `MLPFeatures`, `GRURegressor.features`, `NeuralODEStatic.features` and
`NeuralODESequence.features` expose the last hidden representation, and `split_module`
takes a `method` argument. Existing `__call__` methods are unchanged, so Phase 2–3 results
remain reproducible. Needed for `phase3c-fair-v1`, where every model uses the closed-form
readout (D-0029).

## D-0031 — Sakuu dataset audit and CE target (2026-12-09, approved by Carlos the same day)

**Facts** (`docs/DATA_AUDIT_SAKUU.md`): 23 cells, 4 groups, 11 029 cycles; per-cycle CE has a
robust SD of 0.16–0.64 pp against a median inefficiency of ≈ 0.15 pp, with a ≈ 24 h periodic
fluctuation and 17–61 % of cycles above 100 %; a 20-cycle cumulative CE reduces the noise to
≈ 0.05 pp; absolute CE offsets of ≈ 0.1 pp exist; licence not verified; no design metadata
or temperature in the archive.

**Proposed decision (not yet taken).** Use a smoothed target (20-cycle cumulative
inefficiency) and/or capacity fade with knee onset instead of raw per-cycle CE; group-held-out
evaluation; no redistribution until the licence is confirmed. The master spec's task
definition (§6.1, K = 10/20/50 → H = 10/25/50 on per-cycle CE) is not meaningful on this
dataset as written. Changing the scientific target requires Carlos's approval (§1.1).

## D-0032 — BIRN-Physics go/no-go on synthetic cells: draft only (2026-12-09, open)

**State.** Implemented and tested: independent non-mass-action generator
(`birn.synthetic_li_metal`), mass-action mechanism with named species and per-cell latent
effects (`birn.physics.LiMetalCycleModel`), autoregressive GRU forecaster, experiment script
and draft config (`phase4a`). The experiment was **not frozen and not run**.

**Calibration observation** (separate calibration-only cells, seeds 71000–79002, 8 training
cells; not the experiment's data): BIRN-Physics validation RMSE 3.9 pp vs GRU 0.83 pp;
on the calibration test cells 2.8 vs 1.2 pp in distribution and 12.0 vs 11.4 pp at the unseen
current. The first mechanism is therefore mis-specified for this generator (no SEI-thickness
limitation, linear instead of super-linear current dependence, two latent effects only).

**Consequences.** Paused in favour of the real-data audit requested by the project lead.
Before freezing: revise the mechanism using training/validation data only (e.g. inhibition
kinetics `k/(1 + K_i S)`, a second-order current step), or accept a negative result with the
simple mechanism. Any revision must be documented here to avoid tuning the model to the
generator.

## D-0033 — Real-data benchmark design `phase4b-sakuu-forecast-v1` (2026-12-09, active)

**Decision** (following Carlos's approval of D-0031). Primary target: capacity retention
(trailing 9-cycle median, % of initial); secondary: 20-cycle cumulative inefficiency (pp).
Forecast from K = 50 or 100 regular cycles to cycle 450 (or the cell's last cycle);
leave-one-cell-out and leave-one-group-out; cell-level bootstrap intervals. Models:
persistence, linear extrapolation, training-mean curve, ridge, autoregressive GRU, and
BIRN-Physics (`FullCellFadeModel`: activation, baseline and rate-dependent fade, electrolyte
consumption, two dry-out steps; 7 global parameters, 3 latent effects per cell fitted on the
observed cycles only).

**Choices made a priori and their limits.** Hyperparameters are fixed without tuning on
held-out cells (every cell is a test cell in some fold); only crashes, timing and the
training-cell loss were inspected before freezing. The mechanism has no voltage, impedance
or temperature physics, and the design differences between groups are not inputs (they are
not available per group); the per-cell latents must absorb them. Inefficiency for
BIRN-Physics is derived from the fade curve plus a per-cell offset, not trained. Licence
handling: D-0031 and the manifest (CC BY-NC article; no redistribution).

## D-0034 — Commit identity (2026-12-10, active; chosen by Carlos)

**Fact.** The 29 commits up to `51f8b43` were created in the agent's cloud workspace and carry
author and committer `Claude <noreply@anthropic.com>`. They were pushed unchanged to the private
GitHub repository on 2026-12-10 (10 branches).

**Decision.** From this commit on, commits prepared by the agent use Carlos's Git identity
(`C. H. Guerrero Navarro <humbertogn@tamu.edu>`), with the AI-assistance trailer kept at the end
of the message. Carlos authorised this on 2026-12-10. AI assistance is not authorship
(master spec §1.1).

**Not done.** The existing 29 commits were not rewritten. Rewriting them requires a history
rewrite and a force-push of every branch, which needs Carlos's explicit authorisation.

## D-0035 — External literature search integrated as second-hand evidence (2026-12-10, active)

**Decision.** `docs/LITERATURE.md` now records the results of an AI-assisted web search run by
Carlos on 2026-12-10, at evidence level `Reported`: the report states that sources were opened,
but its links were lost on export and no project member has opened them. Three evidence levels
(`Source opened`, `Reported`, `Memory`) replace the former yes/no column. Only `Source opened`
rows may be cited in a manuscript. This partly supersedes D-0007: four leads recalled from
memory are now listed, in a separate section and labelled as such.

**Consequences for scope (no experiment changed).**
- No novelty claim for "learning with chemical reaction networks" or for "application to
  batteries" in general; both are reported as prior art.
- The closed-form readout is referred to as variable projection / separable nonlinear least
  squares, a known technique.
- The residence-time line is to be treated as a re-derivation of the gamma memory until that
  literature is searched; `phase5a-trainable-pfr-v1` already showed that training residence
  times does not make it competitive.
- For the real data, voltage-derived features are the supported next direction; a comparison
  with the dataset authors' follow-up study requires reading it in full and a common protocol.

## D-0036 — BIRN-Plant extension: scope, audit and Phase 1 design (2026-12-10, active)

**Decision.** Adopt `docs/BIRN_PLANT_RESEARCH_AND_IMPLEMENTATION.md` (supplied by Carlos) as a
supplement to the master specification. Executed scope: its Phase 0 (audit, protocol) and
minimal Phase 1 (exact primitives), then stop for review. No learning experiment was run.

**Reused, not duplicated.** Readout and variable projection (`birn.readout`), metrics, task
generators, solvers (as numerical references), provenance manifests, test tolerances and
finite-difference conventions. The amount-based `CompartmentNetwork` remains the physical
dynamic model; `birn.plant` adds only what was missing: closed-form transitions for linear
units, a causal interpolated delay, algebraic routing units and one analytic activation.
Not added because nothing needs them yet: a flowsheet graph object, model classes, gated
tanks, recycle, exact membrane exchange, a configuration format for plant runs.

**Design choices.**
- Rates `a = 1/τ ≥ 0` are the primitive argument of the tank update so that a closed valve
  (`a = 0`) is representable; `bounded_time_constant` gives the trainable form.
- The cascade transition uses one exponential of the augmented matrix (no inverse of `A`).
- Structural arguments are validated when concrete; traced delays are clamped to
  `[0, max_delay]` and documented as such, because a traced value cannot raise.
- Zero total flow in the physical mixer yields an inactive stream (`Q = 0`, `c = 0`); no
  epsilon is added to a balance.
- Tolerances for the new tests were added to `tests/tolerances.py` before the first run.

**First test run: 41 passed, 2 failed; both were test errors, fixed without changing a
declared tolerance.**
1. The splitting-convergence test demanded an error ratio below 2.4 for every halving; the
   measured ratios were 2.41, 2.19, 2.09, 2.04 (first order, approaching 2 from above). The
   test now checks monotone decrease and the two finest ratios.
2. A streaming-buffer test demanded bitwise equality between eager and compiled evaluation
   of the interpolation; they differ in the last bit (2.2e-16). It now uses atol 1e-14.
   Causality tests keep bitwise identity (same compiled function, different future inputs).

**Measured (2 CPU cores, float64, `examples/plant_memory.py`, 32 tanks, 1000 steps).**
Exact update vs training solver: max state difference 5.7e-7; vs tight solver: 3.2e-11.
Steady-state speed-up of the exact update over the adaptive solver on the same equations,
over seven runs of the script: forward 25–38×, gradient of a variable-projection objective
36–53×. Gradient difference from the exact update: 1.9e-3 relative with the training solver,
6.5e-9 with the tight solver; standardized line features have condition number ≈ 2e16.
This measures one linear unit only; it is not a model-level or GRU comparison.

**Audit findings** are listed in `docs/PLANT_PROTOCOL.md` §4. The Phase 2 design and the
primary outcome in §5 of that file are proposals awaiting Carlos's approval.

## D-0037 — Freeze of `plant-phase2-memory-v1` and `plant-phase3-hybrid-v1` (2026-12-10, active)

**Decision.** Following Carlos's approval of `docs/PLANT_PROTOCOL.md` §5, both experiments are
defined in `docs/PLANT_PROTOCOL.md` §6–7 and `configs/plant/*.json` and committed together
before any test-set evaluation. Phase 3 carries the pre-registered decision rule of the
extension; Phase 2 is calibration.

**Library additions made for these experiments (tested):** tasks `multi_delay_task` and
`delayed_product`; discrete gamma memory; reaction unit `A + B <-> P` in a mixed tank
(numerical) and its closed-form weak-reaction limit; feature-model constructors
(`birn.plant.models`); controls `make_linear_ssm`, `lag_product_features`, `esn_features`
(`birn.baselines`); runner `benchmarks/plant/run.py` with budget guard and resume.

**Test corrections while writing them (no code defect).** (1) A test assumed that the
weak-reaction limit of the reaction unit is "filter of the product of the feeds"; it is the
filtered product of the *filtered* feeds. The closed-form limit was implemented
(`weak_reaction_rollout`) and the explicit-product unit kept as a separate control.
(2) Limit tolerances were replaced by a convergence-order check (error ≈ 2.8 k_f, ratio 10
per decade). (3) `make_linear_ssm` wrote into a read-only array (fixed).

**Seen before freezing (calibration data seeds, validation split, learning rate 0.03, model
seed 0; not test results).** Phase 3 models, validation NRMSE on delayed product / NARMA-10:
plant_hybrid 0.0034 / 0.119; plant_weak 0.0033 / 0.118; plant_product 0.369 / 0.077;
plant_linear 0.367 / 0.358; tapped_delay32 0.367 / 0.352; lag_product11 0.0000 / 0.350;
delay_mlp 0.0041 / 0.282; esn32 0.394 / 0.657; gru16 0.0051 / 0.033. A subset of Phase 2
models on NARMA-10: between 0.023 (gru_k32) and 0.78 (tapped_delay_k8). In a follow-up look at
one calibration run, the explicit-product units did not find the right pair of delays on the
delayed-product task at this learning rate (delays stopped at 4.15 and 1.39 instead of 5 and
0), whereas the weak-reaction units did. **Nothing was changed after seeing these values**;
the weaker optimisation of `plant_product` is left as it is and must be kept in mind when
reading that control.

## D-0038 — Outcome of the BIRN-Plant primary experiment (2026-12-10, closed)

**Result.** `plant-phase3-hybrid-v1`, run from the frozen commit `26b0508`: the decision rule
is not met on either task (delayed product: candidate 0.0053 vs 2.7e-5 for lag-product
regression; NARMA-10: 0.148 vs 0.024 for GRU-32; the candidate is better in 0 of 5 seeds on
both, and 16–19 times slower to train than GRU-32). `plant-phase2-memory-v1` behaved as the
calibration phase was expected to. Full tables and readings: `docs/PLANT_RESULTS.md`.

**Decision (application of the rule fixed in D-0037).** The broad claim of the extension —
that networks of reaction and transport units learn nonlinear temporal systems with a better
trade-off than matched generic models — is **dropped**. Hypotheses of the specification:
H1 not supported (the discrete gamma memory is equal or better than tanks in series; the tank
bank equals a diagonal state-space model); H2 not supported (explicit products explain the
gain of the interaction units, and do better); H3 supported as an engineering statement only
(closed-form units train faster than a GRU of equal size; the kinetic units do not).
H4–H6 were not tested.

**What is kept as fact.** Closed-form process units are cheap and exact; trainable delay taps
with product units form a compact model (48 nonlinear parameters) that recovers the
generating lags; reaction kinetics added cost and no accuracy. The parameter-efficiency
observation in `docs/PLANT_RESULTS.md` §2 is exploratory and post hoc.

**Not to be done.** No re-run of these experiments with changed settings under the same
names; no battery experiment motivated by looking for a favourable result (specification
§7.5). Plant Phases 4–7 are not started and need a new justification and Carlos's decision.

**Compute used.** Phase 2: 1771 s; Phase 3: 3615 s of wall time on 2 cores (about 3 CPU-hours
in total; budgets 2 and 3.5 CPU-hours), plus about 6.5 minutes of calibration runs.

## D-0039 — Freeze of `aging-physics-v1` (2026-12-11, active)

**Request (Carlos, 2026-12-10).** Test a different hypothesis after the negative BIRN and
BIRN-Plant results: whether physicochemical knowledge built into the architecture helps with
scarce data, extrapolation to unseen temperature/current/kinetics, mechanism recovery and
noise, on synthetic degradation data from known mechanisms (SEI growth, loss of active
lithium, parasitic reactions), against BIRN-Physics, GRU, LSTM, Neural ODE, PINN and a
conventional mechanistic model; at least five seeds; frozen protocol, metrics and success
criteria; identifiability, cost and negative results.

**Decision.** Protocol `docs/AGING_PROTOCOL.md`, configuration
`configs/aging/aging_physics_v1.json`, code `src/birn/aging/` and `benchmarks/aging/`,
committed before any evaluation on the experiment's cells. It supersedes the unfrozen draft
`phase4a` (D-0032), whose generator and mechanism did not match; its files are kept.

**BIRN-Physics for this study (modification, with justification).** A reaction network with
named species (cyclable lithium, SEI lithium, dead lithium, electrolyte), exact lithium
conservation, Arrhenius temperature factors and **generalized-mass-action kinetics with
learned orders** (power-law approximation of an unknown rate law; reduces to mass action for
integer orders). It receives less knowledge than the mechanistic model (which knows the rate
laws) and the PINN (same equations). Evaluated with exact per-cycle transitions (lesson of
BIRN-Plant), not an adaptive solver.

**Changes made during calibration, on calibration cells only** (different data seed; never
the experiment's cells):
1. Unbounded kinetic orders let the SEI order drift towards 1 and forecasts at unseen
   temperatures diverged (capacity ~1e24). Orders are now bounded to (−3, 3) and the SEI is
   passivating (order in `s` in (−3, 0)); capacity is floored at zero in the bookkeeping of
   all state-space physical models.
2. With a N(0, 1) prior on the per-cell latents even the true model erred by 3.1 pp at high
   noise. The context fit now uses an empirical-Bayes prior (RMS of the model's own training
   latents; 1 below 3 training cells), identically for every latent model. The oracle uses the
   true spread (0.2).
3. Mini-batch Adam left the mechanistic fit 328 log-likelihood units above the true
   parameters after 3000 steps. The three closed-form physical models use full-batch L-BFGS
   (1500 iterations; reaches the likelihood of the true parameters in about 6 s for 25 cells).
   The neural models keep mini-batch Adam.
4. Activation energies are stored in units of 50 kJ/mol (order-one parameters for Adam).

**Identifiability already visible in calibration (25 cells, 15–35 °C).** Starting from the fit
and from the truth, the likelihood differs by < 1 unit between `Ea_p` = −27 and −46 kJ/mol: a
flat valley, i.e. the plating activation energy is practically unidentifiable from this
temperature range. Recorded as an expectation, not a result.

**Learning rates (Adam models)**, selected on the calibration cells at 25 % data, medium noise,
replicate 0, by best validation forecast error (pp). The first grid {1e-3, 3e-3, 1e-2} put
every optimum on an edge, so it was extended to {3e-4, …, 3e-2} before freezing:

| Model | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | Selected |
|---|---|---|---|---|---|---|
| pinn | 0.909 | 0.475 | 0.503 | 0.586 | 0.495 | 0.001 |
| neural_ode | 1.382 | 0.378 | 0.387 | 0.494 | 0.465 | 0.001 |
| gru | 0.669 | 0.699 | 0.722 | 0.411 | 0.497 | 0.01 |
| lstm | 0.722 | 0.709 | 0.784 | 0.802 | 0.868 | 0.001 |

Calibration validation errors of the L-BFGS models (same cells): mechanistic 0.288, BIRN-Physics
0.280, semi-empirical 1.364 pp. These are calibration numbers, not results.

**Errors found by the tests before freezing (no tolerance changed).** (1) First run of the 34
new tests: 1 failure — the decision-rule fixture contained only the in-distribution set;
`aging_summary.values` now returns `None` for a missing set instead of raising. (2) First run
of the full suite: 7 BIRN-Plant protocol tests failed because both benchmarks had a module
named `run` and pytest imported the ageing one first; the ageing modules are now
`aging_summary.py` / `aging_figures.py` and tests load the runner under a unique name.
Full suite after the fixes: 259 passed (225 existing + 34 new).

## D-0040 — Outcome of `aging-physics-v1` (2026-12-11, closed)

**Run.** All 295 jobs from the frozen commit `a03380a`, clean tree, 0 failed; ≈ 2.4 h per worker.
Full results: `docs/AGING_RESULTS.md`.

**Registered outcome.**

| Model | E1 data efficiency | E2 extrapolation | E3 mechanisms (100 %) | E4 noise | E5 vs mechanistic |
|---|---|---|---|---|---|
| BIRN-Physics | not supported (1/3) | supported (5/6) | not supported (Ea_s off by 6.2 kJ/mol) | not supported | neither adds value nor non-inferior |
| Mechanistic | supported (3/3) | supported (6/6) | supported | not supported (high noise) | — |
| PINN | not supported | not supported | not supported | not supported | — |
| Semi-empirical | not supported | not supported (3/6) | not supported | not supported | — |

**Decision.** In this best-case synthetic setting, physical knowledge that includes the rate
laws gives a real advantage for scarce data, extrapolation and mechanism recovery. The project's
own architecture (reaction network with learned orders) keeps the extrapolation advantage only
with enough data and never reaches the conventional mechanistic model; no claim of superiority
for BIRN-Physics is made.

**Post hoc analyses (exploratory, do not change the outcome)**, scripts committed in
`benchmarks/aging/posthoc_*.py`:
1. The 100-cell training pool has a finite-sample Arrhenius slope in its per-cell multipliers
   (+1.86, −0.93, −0.10 kJ/mol); the mechanistic estimates at 100 cells match the
   pool-implied values, so their deviation from the nominal values is in the sample.
2. Activation energies are identified only through the population assumption on the per-cell
   latents: marginal standard errors (latents free) are 15–140 times the conditional ones
   (≈ 46 kJ/mol at 10 cells, ≈ 12 at 100). The conditional Fisher analysis of the frozen summary
   understates their uncertainty.
3. **Protocol flaw:** the loss used fixed scales equal to the medium noise for every noise
   level. Re-running the high-noise block with the true scales (oracle, mechanistic,
   BIRN-Physics, Neural ODE) lowers the in-distribution error of BIRN-Physics from 2.77 to 0.46 pp
   and of the mechanistic model from 1.03 to 0.44 pp (Neural ODE 0.93 → 0.70). The registered E4
   failure is mainly due to this weighting. Future protocols must scale the likelihood by the
   (estimated) measurement noise of each data set.

**Not to be done.** No re-run of `aging-physics-v1` with changed settings under the same name.
A follow-up would be a new, pre-registered experiment (for example: noise-scaled likelihood,
temperature steps within cells, mis-specified generators).


## D-0041 — Freeze of `interrogation-v1` (2026-12-11, active)

**Request (Carlos, 2026-12-11).** New direction, provisionally *Electrochemical Interrogation
AI* (`interrogation` in the repository): identify electrochemical mechanisms by choosing
experiments. Virtual batteries with known, partially known and unknown mechanisms; compare
constant, randomly varied and information-selected protocols on rate-constant recovery,
identifiability, uncertainty, unknown-mechanism detection, extrapolation and cells needed;
estimate noise instead of fixing loss scales; new generators including mis-specified ones;
protocol frozen before evaluation; start simple. Carlos approved starting Phase 0 (new
generators, protocol, frozen rules) and Phase 1 (batch, non-adaptive comparison).

**Decision.** Protocol `docs/INTERROGATION_PROTOCOL.md`, configuration
`configs/interrogation/interrogation_v1.json`, frozen designs
`configs/interrogation/interrogation_v1_designs.json` and calibration
`configs/interrogation/interrogation_v1_calibration.json`, code `src/birn/interrogation/`
and `benchmarks/interrogation/`, committed before any evaluation world was simulated.
Earlier results and code are kept unchanged (`aging-physics-v1` modules are imported, not
modified).

**Choices made during development and calibration (never on evaluation worlds):**
1. Detection by a *relaxation test* (how much better a relaxed BIRN-Physics fits than the
   best textbook hypothesis) as the primary detector, with the residual block-misfit test as
   secondary: in development examples the misfit test stayed near zero in mis-specified
   worlds while the relaxed network fitted them markedly better.
2. BIRN-Physics variant `monotone` (non-negative orders in the reactant amounts `Q` and `E`,
   justified because a rate should not grow as its reactants are depleted), after the `free`
   variant of `aging-physics-v1` diverged at 50 °C in a development example. Primary variant
   chosen by a rule stated before calibration (lower calibration extrapolation RMSE):
   `monotone` 3.42 pp vs `free` 3.84 pp; both are evaluated.
3. Thresholds of both detectors calibrated per budget to 5 % false alarms on calibration
   `known` worlds; the BIRN step limit (600) is part of the calibrated procedure even though
   15 % of `monotone` fits reach it.
4. Levenberg–Marquardt from `optimistix` (already a dependency of `diffrax`, now declared
   explicitly) instead of mini-batch optimisers: every term is a residual and the Gauss–Newton
   matrix gives the Laplace evidence and the marginal uncertainties.

**Stop rule.** If Q2 (optimised vs random) is not supported, no adaptive phase.

## D-0042 — Outcome of `interrogation-v1` (2026-12-11, closed)

**Run.** 4800/4800 campaigns, 0 failed, from the frozen commit `360f203` (one cloud restart;
resumed from the same code, no duplicates). Results: `docs/INTERROGATION_RESULTS.md`.

| Question | Outcome |
|---|---|
| Q1 varied vs constant protocols | supported only in correctly specified worlds (6/22; 4/6 known, 2/16 mis-specified) |
| Q2 optimised vs random protocols | supported only in correctly specified worlds (6/22; 4/6 known, 2/16 mis-specified; 2 reversed) |
| Q3 BIRN-Physics as a predictor | not supported (2/4: better with wrong-form rate laws, not with a missing mechanism) |
| Q4 relaxation vs residual detection | not supported (2/4: better for wrong-form rate laws, worse for a missing mechanism at 8 cells) |

**Decision.** With correct models, experimental design gives a large advantage (one D-optimal
cell estimates activation energies better than eight cells of a conventional constant
matrix). Under mis-specification the advantage disappears, optimised designs give confident
wrong answers, and model comparison within a closed family attributes a missing mechanism
to an existing one. By the stop rule, **no adaptive phase**. BIRN-Physics is not pursued as a
predictor in this line; its role as a detector of wrong rate laws (relaxation test) is
recorded. The protocol text miscounted the mis-specified comparisons (14 instead of 16);
the frozen code used 16 and the outcomes do not depend on it.

**Possible follow-up (needs Carlos's decision; new pre-registered experiment):** designs for
model criticism (maximise discrepancy between textbook and relaxed models, or detection
power over plausible missing mechanisms, cold and hot), an open hypothesis family with a
"none of the above" option, richer observables (voltage curves).

## D-0043 — Freeze of `criticism-v1` (2026-12-12, active)

**Request (Carlos, 2026-12-12).** A synthetic-only result is not enough for a publication;
start with PyBaMM. Goal agreed in plain words: test whether a method, with few cells and
well-chosen tests, notices when the simple textbook ageing model is not enough and says where
it fails, on realistic virtual batteries we did not write ourselves (PyBaMM), and whether
voltage-curve diagnostics help more than design.

**Decision.** Protocol `docs/CRITICISM_PROTOCOL.md`; designs frozen in `b57d755` before any
evaluation world was simulated; thresholds and decision code frozen in the next commit,
before any evaluation campaign was fitted or any evaluation output inspected (evaluation
simulations were already running from the frozen designs). PyBaMM runs in its own
environment (`.venv-pybamm`, PyBaMM 26.12.0.0); the JAX code never imports it.

**Choices made on development and calibration worlds:**
1. World types `sei`, `plating` (fast dead-lithium formation), `cracking`; PyBaMM's
   "irreversible" plating and slow dead-lithium plating were rejected (first-charge loss of
   ~5 %; indistinguishable from `sei`).
2. Textbook model SEI-only: no textbook plating law fitted the PyBaMM plating worlds (plating
   loss nearly independent of charge rate, strongest when cold), so plating is a missing
   mechanism. The first cycle of each segment is not used (it follows a 25 °C charge).
3. Extension E5 (cold loss) added to the library after pilot fits of a plating world.
4. Detection thresholds per design: pooled thresholds gave false alarms from 0 to 15 %
   across designs on calibration `sei` worlds.
5. Memory: PyBaMM output sampled every 10 minutes (4.6 GB to 0.46 GB per simulation, same
   capacities to 4 decimals).

## D-0044 — Outcome of `criticism-v1` (2026-12-12, closed)

**Run.** 564 PyBaMM DFN simulations (all complete) and 810 evaluation campaigns (0 failed)
from the frozen commits `b57d755` and `fc5bcbc`. Results: `docs/CRITICISM_RESULTS.md`.

| Question | Outcome |
|---|---|
| Q1 criticism vs conventional design | not supported (1/6; ceiling) |
| Q2 criticism vs D-optimal design | not supported (0/6; both at 100 %) |
| Q3 voltage diagnostics vs design | no clear difference (design better in 2/6, never worse) |
| Q4 relaxed model extrapolation | not supported (8-18 % lower error, threshold 20 %) |

**Decision.** Varying temperature within each cell is what makes a missing mechanism
detectable from one cell; a criticism-specific design adds signal strength (median library
statistic 99 vs 36 for D-optimal with one cell) but not detection rate at these mechanism
strengths. Voltage diagnostics at realistic noise did not help. The generic library
localises *conditions* (extra loss when cold) but does not separate plating from cracking.
False alarms on evaluation SEI worlds ranged 0-23 % against a calibrated 5 %: thresholds
from 8 null worlds are too uncertain. By the stop rule, criticism-oriented batch design is
not pursued further in this form. A possible follow-up (Carlos's decision, new
pre-registration): dose-response with weaker missing mechanisms and observables that
separate mechanisms (voltage relaxation, impedance).

## D-0045 — Freeze of `hybrid-v1` (BIRN-Hybrid first execution) (2026-12-14, active)

**Request (Carlos, 2026-12-14).** A last architectural hypothesis: chemical-kinetics layers
inside conventional networks (activations, interactions, residual blocks), with rational,
multiplicative and residual controls, quantitative criteria fixed before confirmatory tests,
3-seed calibration and 5-seed confirmation; first execution on synthetic problems, then a
decision on real data and recurrent variants.

**Decision.** Protocol `docs/HYBRID_PROTOCOL.md`, configuration
`configs/hybrid/hybrid_v1.json`, frozen selection `configs/hybrid/hybrid_v1_selection.json`,
analysis `benchmarks/hybrid/hybrid_summary.py`, committed before any evaluation run.

**Choices made during development and calibration (no evaluation data seen):**
1. Original ODE-solved BIRN not re-run (phase-3 Friedman numbers reused); `BIRN(h)` in the
   residual block is the closed-form chemical block.
2. Odd extension `x h(|x|)` for signed inputs (the form `sign(x) f(|x|)` has zero
   automatic-differentiation slope at 0).
3. Learning-rate grid extended to 3e-2 (upper edge chosen in 245/390 pairs).
4. Cost (H6) measured after calibration on the idle machine; thresholds written before.
5. Interaction pairs `(i, i+1 mod W)`, each pair in its own compartment (closed form).

## D-0046 — Outcome of `hybrid-v1` (2026-12-14, closed)

**Run.** Calibration 780 jobs and evaluation 426 jobs, 0 failed, from the frozen commit
`8388bff`; about 3.4 CPU-hours (budget 4). Results: `docs/HYBRID_RESULTS.md`.

| Hypothesis | Outcome |
|---|---|
| H1 activations, ID | not supported (better 3, worse 8 of 13) |
| H2 parameter efficiency | not supported (3 vs 3) |
| H3 data efficiency | not supported (5 / 8 of 21; wins only in favourable problems) |
| H4 extrapolation | not supported (3 / 8) |
| H5 interactions | not supported (1 / 4) |
| H6 cost | not supported (2 of 6 activations within 1.25× GELU; kinetic interaction 1.68× product) |
| H7 specialisation | not supported (4 consistent problems, 1 dominant kinetics) |
| Residual chemical block | no advantage (0 / 10); the branch is used (median contribution 0.38) |

**Decision.** By the continuation rule fixed in D-0045: no real-data phase, no recurrent or
temporal phase, no adaptive layer; development of BIRN-Hybrid architectures stops. Kept as
fact: the closed forms and their exact equivalences (softsign, ISRU, rational, symmetric
logarithm, product and smooth-minimum limits) and their numerical safety. The post hoc
observation on `chem2_softplus` (`docs/HYBRID_RESULTS.md` §7) is exploratory and is not a
result.

## D-0047 — Freeze of `forecast-v1` (2026-12-16)

**Question (Carlos, 2026-12-15).** On PyBaMM synthetic data, use hybrid and exotic
architectures (not BIRN layers) to forecast ageing better. Protocol:
`docs/FORECAST_PROTOCOL.md`.

**Frozen.** Fleet of 260 PyBaMM DFN cells (OKane2022, all degradation mechanisms; 149 / 30
/ 50 / 27 usable cells in train / val / test_id / test_ood after attrition). Task: from the
first 50 cycles and the known future protocol, forecast capacity over cycles 52–250. Ten
models (curve, phys, gbt, gru, neural; hybrids ude_mlp, ude_kan, ude_sparse, ude_seq,
phys_gbt) plus the hybrid ensemble; configurations chosen on validation
(`configs/forecast/forecast_v1_selection.json`); hypotheses F1–F5 with the advantage rule
(≥ 10 % lower mean per-cell RMSE and a 95 % bootstrap CI of the paired difference below 0).

**Choices.**
1. Amortized (encoder) latents are allowed as an option for every fleet model and chosen on
   validation; they won for all of them.
2. Seeds 0–2 for every seed-dependent model; per-cell RMSE averaged over seeds.
3. Data-efficiency runs (37 and 75 training cells) for every model.
4. Group representatives chosen on the validation RMSE of the final runs.

## D-0048 — Outcome of `forecast-v1` (2026-12-16)

**Run.** From the frozen commit `03c15cf`: 26 final runs and 52 data-efficiency runs, 0
failed; about 3.9 h of recorded training time. Results: `docs/FORECAST_RESULTS.md`.

| Hypothesis | Outcome |
|---|---|
| F1 best hybrid vs best non-hybrid, test_id | not supported (0.149 vs 0.147) |
| F2 same, test_ood | supported (0.799 vs 0.923, 13.4 % lower, CI upper −0.004) |
| F3 best hybrid vs physics only | supported (test_id 0.149 vs 0.270; test_ood 0.799 vs 0.948) |
| F4 best hybrid vs best black box | not supported (fails on test_id) |
| F5 37 training cells, hybrid vs black box | supported (0.256 vs 0.397) |

**Findings kept.** Physics-structured hybrids are data-efficient and somewhat better out of
range; with ample in-range data a neural ODE with the same encoder catches up. KAN,
sparse-library and stacked-tree corrections are no better than an MLP correction. Amortized
latents are the most important single ingredient. Post hoc (`exploratory.json`): the
out-of-range gain holds for single UDE models but is narrow for the registered equal-weight
ensemble. No model anticipates the transport-limited capacity collapse of two OOD cells.

**Decision.** `forecast-v1` is closed. A follow-up (porosity or resistance state in the
compact physics, calibrated uncertainty, measured cells) is Carlos's decision.


## D-0049 — `forecast-v2`: development on v1 cells, freeze, fresh test cells (2026-12-16)

**Request (Carlos, 2026-12-16).** Continue on this route; freedom to modify architectures to
improve the forecasts.

**Design.** forecast-v1's test cells are now development data. 80 fresh cells (test2_id 50,
test2_ood 30; seeds 34000+ and 35000+) were simulated with the same generator; they were not
looked at before this freeze. Protocol: `docs/FORECAST_V2_PROTOCOL.md`.

**Development findings (v1 cells).** About 85 % of the in-range error is latent inference from
the early window (full-trajectory latents 0.022 vs forecast 0.138); true multipliers would
only reach 0.097. Voltage-curve features, extra features, encoder weight decay, EMA, clipped
correction inputs, protocol-conditioned encoders and a simulation-trained encoder did not
help robustly (several hurt). Combining architectures did: the equal-weight ensemble of
`ude_mlp`, `ude_seq`, `ude_kan` and `gru` seed ensembles (chosen on validation).

**Frozen.** v1 model configurations; 5 seeds for the ensemble members, `neural`; 3 for
`phys`; 37-cell runs with 3 seeds; candidate `ens_v2`; comparisons V1–V5 and replication
R1–R3, R5 on test2 with the v1 advantage rule. Code changes since D-0048: optional encoder
weight decay, EMA and clipped correction inputs in `fleet.py` (off by default; v1 results
unchanged), measured RPT voltage curves in the loader (drawn after the v1 noise, which is
therefore unchanged), `run_v2.py`, `forecast_v2_summary.py`, development scripts.

## D-0050 — Outcome of `forecast-v2` (2026-12-16)

**Run.** From the frozen commit `379f6cd`: 80 fresh cells (usable 50 in range, 23 out of
range), 48 trained models, 0 failed. Results: `docs/FORECAST_V2_RESULTS.md`.

| Comparison (fresh cells) | Outcome |
|---|---|
| V1 `ens_v2` vs `ude_mlp` single, in range | supported (0.132 vs 0.161) |
| V2 `ens_v2` vs `ude_mlp` 5-seed ensemble, in range | not supported (0.132 vs 0.141) |
| V3 `ens_v2` vs `gru` 5-seed ensemble, in range | supported (0.132 vs 0.163) |
| V4, V5 out of range | not supported (5.6 % and 3.8 % lower) |
| R1 hybrid vs black box, in range | supported (0.161 vs 0.193; v1: parity) |
| R2 the same out of range | not supported (v1 F2 not replicated) |
| R3 hybrid vs physics | in range yes (48 %), out of range 8 % (below the rule) |
| R5 37 training cells | supported (0.337 vs 0.435; replicates F5) |

**Findings kept.** The ensemble of hybrid UDEs and a GRU is the best forecaster found; most
of its gain is seed ensembling. Hybrids are data-efficient (replicated). Out of range, two
fast-charge collapse cells dominate the error and no architecture helps.

**Decision.** `forecast-v2` is closed. Further gains need new information (more cells, other
early measurements) or a physics state that can produce collapses; Carlos decides.


## D-0051 — `physarum-v1`: scope and freeze of the first execution (2026-12-30)

**Request (Carlos, 2026-12-30).** New direction: adaptive transport networks with structural
memory (BIRN-Physarum), first execution limited to section 17 of his specification.

**Frozen.** Protocol `docs/PHYSARUM_PROTOCOL.md`; primary model `P2_linear`; matched controls
gru_params, hebbian, fast_weights, fwp; rules M, H1-H3, H7; three seeds. Deviations from the
specification: the complete graph is used for ablations (cost), although it was asked for as a
limited control only; the literature could not be verified (no web access). Reused: `topology`,
`provenance`, the protocol rules. New: `birn.physarum`, `benchmarks/physarum`.

## D-0052 — Outcome of `physarum-v1` (2026-12-30)

**Run.** Frozen commit `4ce1f01`; 84 runs, 0 crashed. Results: `docs/PHYSARUM_RESULTS.md`.

**Registered.** M, H1, H2, H3 and H7 not supported. Association MSE 0.453 vs 0.162 (best
matched control, fwp); switching RMSE 0.702 vs 0.633 (gru_params). One seed of the primary
model did not train.

**Post hoc.** With stable variants, structural memory is real (99 % kept with nodes reset, about
0 % with edges reset) and equals a Hebbian network on association, but is about 30 % worse
than a fast-weight programmer there, 10-20 % worse in switching, and about 10 times slower.
Mathematically it is a constrained fast-weight network containing Hebbian memory as a limit.

**Decision (frozen rule).** Stop the generic architecture; P3-P5 and electrochemical transfer
are not started. Compute was about 92 CPU-minutes against the 60 requested. Whether to run the
damage test (H5) or study conductance dynamics as a physical model is Carlos's decision.

## D-0053 — `self-repair-v1`: scope and freeze (2026-12-30)

**Request (Carlos, 2026-12-30).** Test autonomous structural recovery on the Physarum network
(this reopens the direction stopped in D-0052, only for damage and recovery, H5).

**Frozen.** `docs/SELF_REPAIR_PROTOCOL.md`: two primaries (R2 redistribution, R5 compartment
replacement) against time-matched original dynamics; five pilot criteria; hierarchical bootstrap.
The supplied-archive step was replaced by an independent reproduction because the archive was
not received. Limit: 60 CPU-minutes, enforced by a ledger.

## D-0054 — Outcome of `self-repair-v1` (2026-12-30)

**Run.** Frozen commit `63a705f`; 55.2 of 60 CPU-minutes; no failed runs. `docs/SELF_REPAIR_RESULTS.md`.

**Registered.** PR (R2 redistribution): +1.6 points, below the +5 criterion. PC (R5 replacement): +12.1
[+10.2, +13.9], all five criteria met; confirmed with 10 new seeds, +9.4 [+8.1, +10.7]. The
stronger criterion fails: R5 equals mean replacement and stays below the unrepaired
fast-weight programmer.

**Interpretation.** R5 restores the operating point, immediately, using the trained parameters of the
lost node; it is not autonomous recovery. Node dropout gives the same robustness without repair.
Information survives the damage; access does not. Classified as negative evidence.

**Decision.** No further repair mechanisms for the generic network. Not pushed; Carlos decides.

## D-0055 — `electrochem-v1`: protocol and frozen selection (2026-12-31)

**Request (Carlos, 2026-12-31).** Test reactor architectures on measured Li metal-NMC811 voltage and on
+25-cycle capacity in NMC811 and Li-S, offline, starting from his supplied pilot.

**Frozen before any test prediction.** Protocol `docs/ELECTROCHEM_PROTOCOL.md` with two amendments made
on validation evidence (A1 fair clock for the H1 control, A2 reactor counterpart of the cross spline).
Selection in `configs/electrochem/electrochem_v1_selection.json` with model hashes: best reactor
H1_inventory (19.0 mV), best nonreactor gru8 (15.4 mV); capacity comparators ridge_ratio (NMC) and
trend (Li-S). Data stay in `data/raw` outside Git.

## D-0056 — Outcome of `electrochem-v1` (2026-12-31)

**Run.** Selection frozen in `6c7fbb2`, test scored once. `docs/ELECTROCHEM_RESULTS.md`.

**Registered.** V1 fails: H1_inventory 20.4 mV beats E0 (31.3, 6 of 6 cells) but not gru8 (16.2). V2 not
supported in its three comparisons. C1 is met against the validation-chosen comparators but not
against persistence or the matched polynomial; it is not read as an advantage.

**Findings kept.** A protocol- and age-dependent inventory in one electrochemical compartment
removes 30 % of the error of E0. Kinetic constants are unidentifiable at a single rate, and at constant
current reactor states are only a basis of functions of time.

**Decision.** No more reactor compartments on these data. Not pushed; Carlos decides the next data.

## D-0057 — From architecture research to library maintenance (2027-01-01, active)

**Request (Carlos, 2027-01-01).** Consolidate BIRN into a small Python library, following his brief
"Consolidating Bio-Inspired Reactor Networks into a Python library".

**Decision.** Base `1bdb9be`, the descendant of every other branch (`docs/INTEGRATION_MAP.md`). New
work on `feat/library-consolidation`. The numerical core is reused without changes. Research modules,
protocols and results are preserved and stay off the quick-start path. No new research campaign, model
family, dataset or dependency. Public release, licence and authorship remain Carlos's decisions.

**Rationale.** The studies did not show a predictive advantage for reactor networks. What is worth
keeping is a tested way to build, change and check them next to simple controls.

**Baseline.** 394 tests passed and lint was clean before any edit.

## D-0058 — Design of `birn.lab` 0.1.0rc1 (2027-01-01, active)

**Decision.** One new subpackage, `birn.lab`, over the unchanged core. Choices that the brief left open:

- **Signal loops are rejected**, with the cycle in the message. Delay-buffer feedback is not implemented.
- **Optional defaults are filled in a resolved copy.** The hash and equality use that copy; `to_dict()`
  returns what the user wrote.
- **Joining signals** uses numbered ports (`in1`, `in2`, ...) so that the order is explicit in the edge.
- **Mixer weights may be signed.** `birn.plant.mix_signals` (softmax) is not used in graphs because exact
  weights 0 and 1 are required.
- **Serial tanks** in a graph are a discrete composition; `describe()` says so and points to `cascade`.
- **float32** is allowed, announced in every summary, and gets looser default solver tolerances.
- **A solver that gives up** returns `status="failed"` instead of raising; invalid arguments raise.
- **Exports identify inputs by a hash.** Outputs and states may still contain samples (delays).
- **`trainable` is checked and displayed only.** No graph parameter is fitted in this release (M5).
- **Lessons 7 and 8** of the brief (identifiability, trained dynamics) are pending.
- **Version** `0.1.0rc1`, still `Private :: Do Not Upload`. The source archive leaves out internal documents.

**Protocol.** `library-pulse-v1` was committed in `e606120` before its only run.

**Rationale.** Smallest interface that lets a new user change a network, see what changed and check it.

## D-0059 — Windows confirmation and lesson 7 (2027-01-01, active)

**Windows.** Carlos ran the library tests (170 passed) and the six lessons on Windows from `036ed85`.

**Lesson 7.** Three simulated experiments on one tank with the same number of readings. Settled under a
constant input: every rate fits equally well. Constant input from an empty tank, and pulses: the rate is
determined within about 8 % and 4 %. The lesson reports when an interval misses the true rate (one of its
three noise seeds does) together with the coverage over 2000 repeats, instead of choosing another seed.

**Choices.** Known noise and a likelihood-ratio interval, because they need no new library code. Version
and archives of 0.1.0rc1 are unchanged.

## D-0060 — Trained graph parameters and lesson 8 (2027-01-01, active)

**Request (Carlos, 2027-01-01).** Add the fitting of tank rates, each with its interval and a warning when the
data do not fix it, and lesson 8.

**Design.** `lab.fit(..., training=lab.Training())` fits the `trainable` entries of signal graphs.

- Levenberg-Marquardt from Optimistix, already a dependency, instead of the AdamW loop of
  `birn.training`: few parameters, smooth least squares, no learning rate to tune. The old loop is unchanged.
- The ridge head is solved inside the residuals, so a trained graph and a fixed one use the same readout.
- Profile intervals instead of linear standard errors, because they can have an open side. That is the case
  that matters most (lesson 7).
- A parameter that the data do not fix is reported in capitals in the summary, with the range that fits.
- Physical graphs are not covered. That needs its own data format and is the next candidate.

**A failure found and corrected.** `library-trained-v1` (frozen in `2518ff9`) used 3 starts. They stopped,
in agreement, in a local optimum of the `shift` target in 2 of 3 data sets. The run stays on record. The
default is now 20 starts, the summary announces disagreement between starts, ties go to the declared
start, and `library-trained-v2` (frozen in `800c4e1`) repeated the comparison on new data.

**Outcome.** Training recovers the hidden rates and beats a wrong guess. It does not beat eight fixed tanks
when predicting, and it returns consistent, narrow and meaningless rates for a process without tanks.
`docs/VALIDATION.md`.
