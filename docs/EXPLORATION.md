# Exploration notes — other reactors, other architectures

_2026-12-09. Exploratory material: ideas and one quick screening. Nothing here is a
confirmatory result. Literature status of every idea is **unverified** (no web access in the
sessions so far); "not studied" must not be claimed without a prior-art search._

## 1. Screening of reactor families as chemical reservoirs (`explore-reactor-zoo-v1`)

Script: `benchmarks/synthetic/explore_reactor_zoo.py` (committed before running; settings
chosen a priori, not tuned). Fixed random reactors, 32 state features, closed-form ridge
readout (λ on validation), three seeds, Phase 2 data. Test NRMSE (mean ± SD):

| Family | Delay-3 | Delay-10 | NARMA-10 |
|---|---|---|---|
| last 32 inputs (ideal tapped delay line, linear) | 0.000 | 0.000 | 0.395 |
| **PFR, inert** (32 tanks in series, feed at the inlet) | **0.007 ± 0.000** | **0.611 ± 0.005** | **0.466 ± 0.000** |
| mixed (16 inert tanks + 4 parallel motif CSTRs) | 0.011 ± 0.001 | 0.795 ± 0.002 | 0.485 ± 0.003 |
| PFR + bimolecular mixers (post hoc, see below) | 0.071 ± 0.002 | 0.798 ± 0.001 | 0.479 ± 0.004 |
| echo state network, 32 tanh units | 0.113 ± 0.028 | 0.872 ± 0.063 | 0.621 ± 0.085 |
| PFR with memory motif (8 tanks × 4 species) | 0.216 ± 0.036 | 0.873 ± 0.011 | 0.553 ± 0.004 |
| PFR with motif and 50 % recycle | 0.216 ± 0.032 | 0.856 ± 0.025 | 0.530 ± 0.007 |
| CSTR chain, every tank fed (Phase 3 design) | 0.320 ± 0.025 | 0.906 ± 0.009 | 0.560 ± 0.006 |
| parallel CSTRs | 0.384 ± 0.066 | 0.908 ± 0.002 | 0.566 ± 0.004 |
| non-isothermal exothermic CSTRs (Arrhenius) | 0.694 ± 0.038 | 0.900 ± 0.003 | 0.559 ± 0.004 |
| Brusselator CSTRs | 0.740 ± 0.028 | 0.922 ± 0.008 | 0.583 ± 0.006 |

Readings:

- **Reactor type matters more than kinetics for memory.** A plug-flow-like reactor (tanks in
  series with convection) is a delay line; it reduces the delay-3 error of the CSTR designs
  by ~50× and beats a same-size echo state network on all three tasks. CSTRs are
  low-pass filters with a broad residence-time distribution; they forget *when* things
  happened. This is ordinary residence-time-distribution theory acting as an inductive bias.
- **Memory length is set by the total residence time and dispersion.** 32 tanks with
  τ ≈ 0.37 per tank resolve a 3-step delay almost exactly but not a 10-step delay (0.61),
  where the pulse has dispersed over ≈ ±2 intervals.
- **None of the nonlinear chemistries beat the linear delay line on NARMA-10**, and none
  reaches the linear readout of the raw last 32 inputs (0.395). The exothermic and
  Brusselator reactors, the most nonlinear ones, were the worst: at these settings they
  smear the input instead of computing with it (the Brusselator tanks did not visibly
  oscillate). Nonlinearity that is not aligned with the task does not help.
- **Post hoc idea that did not work.** A delay line whose side streams react with the fresh
  feed (`A + B → P`, a chemical product of "now" and "k steps ago", designed with NARMA-10's
  structure in mind) scored 0.479, no better than the inert line. Probably the tapped
  signal is too dispersed with 14 tanks; not pursued further to avoid tuning to the task.

Limitations: one setting per family, three seeds, three tasks, no trained kinetics. The
trained fair comparison of Phase 3c still stands (GRU-16: 0.036 on NARMA-10).

## 1b. Trainable tubular reactors (`phase5a-trainable-pfr-v1`, frozen before evaluation)

Protocol in `docs/BENCHMARK_PROTOCOL.md`. Variable projection for every trained model;
three seeds; 0 failed runs; solver check ≤ 1.4e-5 on outputs. Test NRMSE:

| Model | Parameters | Delay-10 | NARMA-10 |
|---|---|---|---|
| GRU-32 | 3362 | 0.002 ± 0.000 | **0.023 ± 0.001** |
| GRU-16 | 914 | **0.002 ± 0.001** | 0.036 ± 0.001 |
| last 32 inputs, linear (reference) | — | 0.000 | 0.395 |
| tubular line + bimolecular mixers, trained | 145 | 0.796 ± 0.001 | 0.457 ± 0.006 |
| tubular line, trained | 67 | 0.664 ± 0.005 | 0.467 ± 0.002 |
| tubular line, fixed random (screening; smaller ridge penalty) | — | 0.611 ± 0.005 | 0.466 ± 0.000 |
| GRU-4 | 86 | 0.882 ± 0.000 | 0.551 ± 0.002 |

Readings:

- **Training the residence times did not improve the tubular line** (0.664 vs 0.611 fixed
  on delay-10, where the fixed line also had a smaller readout penalty; 0.467 vs 0.466 on
  NARMA-10). Validation error reached its plateau within ~100 steps at every learning rate.
- **The limit is physical, not an optimization problem.** A pulse leaving the k-th of N ideal
  tanks has a relative spread of 1/√k: 32 tanks covering a 10-step delay give a spread of
  ≈ 1.8 steps. Tanks in series approach plug flow only as N → ∞; a finite cascade is a
  dispersive delay line, and sharpening it with a linear readout is an ill-conditioned
  deconvolution. A GRU with 16 units learns an exact shift register (0.002).
- **The trained bimolecular mixers help slightly on NARMA-10** (0.457 vs 0.467, a clear
  difference at n = 3) but remain far from the GRU-16 (0.036) and above the linear reference
  on the raw inputs (0.395).
- **Tubular models beat only the parameter-matched GRU-4.** The pattern is the same as in
  Phase 3c: competitive at ≈ 70–150 parameters, an order of magnitude behind a mid-size GRU.

Conclusion: residence-time structure is a real and interpretable inductive bias (it explains
why CSTR networks forget and tubular ones remember), but with ideal mixed tanks as building
blocks it does not reach the memory precision of a small recurrent network.

## 2. Reactor and transport ideas not yet tried

| Idea | Why it could matter | Cost |
|---|---|---|
| ~~Trainable PFR~~ — done in §1b: no gain from training residence times | — | — |
| Sharper delay elements (many more tanks per delay, or an explicit transport-delay/PDE element) | Removes the 1/√N dispersion limit found in §1b | medium |
| PFR with distributed side feeds / side draws (cross-flow, membrane reactor) | Input-dependent delays; convolution-like kernels | low |
| Recycle with trainable ratio and delay | Infinite-impulse-response memory; echo/comb filters | low |
| Packed bed / chromatography (adsorption–desorption) | Species-dependent delays: a chemical filter bank | medium |
| Variable-volume (fed-batch, semi-batch) and switching (SBR) | Gating by flow: write/hold/read memory closer to LSTM gates | medium |
| Bistable / toggle kinetics in CSTRs | Long-term binary memory (flip-flops) | medium |
| Electrochemical cells as units (Butler–Volmer, double layer) | Natural for battery data; exponential nonlinearity with a physical meaning | medium |
| Stochastic reactors (Gillespie / tau-leaping) | Uncertainty and small-number effects; link to kMC | high |
| Reaction–diffusion (PDE) media | Spatial computing; convolution-like | high |

## 3. AI architectures and tools worth exploring around the same core

| Direction | What it would do here | Note |
|---|---|---|
| Hybrid "universal differential equations": mass action + small neural residual projected onto the stoichiometric subspace | Keeps conservation, lets a network absorb model error | most promising for BIRN-Physics |
| Amortized inference: a small encoder (GRU/transformer) predicts the per-cell latent effects instead of optimizing them | Faster, and learns what early data say about a cell | cheap to try on Phase 4b |
| Mechanism discovery: sparse selection over a reaction library (L1/group lasso on rate constants, SINDy/CRNN style, or evolutionary search) | "Learn the reactions", not only the rates | prior art exists (CRNN) |
| Bayesian treatment (HMC/NUTS or variational, e.g. NumPyro) of rate constants and latents | Credible intervals, identifiability diagnostics | 7–10 parameters: feasible |
| Conformal prediction on top of any forecaster | Calibrated intervals with 23 cells | very cheap |
| Gaussian processes / kernel methods on early-cycle features | Strong small-data baseline with uncertainty | cheap |
| Pretrained time-series foundation models (zero-shot) and tabular foundation models | Tests whether generic priors beat domain structure | needs model downloads |
| Features from voltage curves (ΔQ(V), CV-step time, rest relaxation) fed to any model | The unused information in the Sakuu files | highest expected gain on real data |
| Graph neural ODEs over the reactor graph; learned topology with differentiable masks or NEAT | Architecture search over reactor networks | medium |
| LLM-in-the-loop hypothesis generation: propose mechanisms, fit, score, revise under a frozen protocol | Automates what was done by hand in Phases 4a–4b | needs strict leakage control |
| Surrogate + optimization / reinforcement learning (charging protocols), active learning for experiment selection | Uses a mechanistic surrogate for decisions rather than prediction | needs a trustworthy surrogate |
| Physical reservoir analogies (microfluidic or electrochemical hardware) | The delay-line result maps directly onto tubular hardware | long term |
