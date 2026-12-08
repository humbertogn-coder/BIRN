# Status

_Last updated: 2026-12-08 — Phase 2 pilot (`phase2-pilot-v1`) completed._

## Summary

| Phase | State |
|---|---|
| 0 — Setup and prior art | Partially complete: repository, packaging, docs, CI file, local clone with GitHub remote configured. **Open:** first push (Carlos), literature verification, public data audit, Windows install check. |
| 1 — Mathematical core | Implemented and verified on Linux (Python 3.12/3.13) and native Windows 11 (Python 3.12). **Open:** tanks-in-series convection, additional kinetics. |
| 2 — Trainable fixed networks | Static and sequence reactor models, training loop, baselines, frozen pilot run. **Gate passed** (low bar: beat trivial baselines). BIRN is clearly weaker than MLP/GRU and than linear lag regression on temporal tasks. **Open:** estimator-style API. |
| 3+ | Not started. |

No claim is made that BIRN beats LSTM/GRU, predicts coulombic efficiency, or is novel.

## Environment

| Item | Finding |
|---|---|
| Agent workspace | Linux cloud VM, 2 CPU cores, 7.8 GiB RAM, no GPU, Python 3.13.18 |
| Carlos's computer | Windows x64; repository at `C:\Users\humbe\OneDrive\Documents\Claude\BIRN` with `origin = https://github.com/humbertogn-coder/BIRN.git` (empty remote, no push yet; visibility unverified — possibly public) |
| GitHub | Not linked to the agent session; pushes are done by Carlos |
| JAX stack | jax/jaxlib 0.12.1, diffrax 0.7.2, equinox 0.13.8, optax 0.2.9; scikit-learn 1.9.1 (dev) |
| Python constraint | JAX 0.12.1 requires Python >= 3.12 (D-0003) |
| Web access | Not available — literature and dataset checks deferred (D-0007) |

## Phase 1 — mathematical core (unchanged since 2026-12-08)

All Phase 1 checks pass (analytic errors 1e-11–1e-16, RK4 order → 4, moiety drift
≤ 1.8e-15, open-system balance 1.4e-15, autodiff vs FD 4.9e-8). Full table and negative
results: see Git history of this file at commit `22d9482` and `docs/MATHEMATICS.md` §1–7.
Key caveat retained: **conservation is not accuracy** (any Runge–Kutta method conserves
linear invariants at any step size).

**Windows check (2026-12-08, Carlos's machine):** Windows 11 (10.0.26200), Python 3.12.16,
jax/jaxlib 0.12.1 CPU, clean tree at `22d9482`; pytest recorded 74 tests with no failures;
`examples/phase1_reference_checks.py` reproduced 61 of 63 metrics bit-for-bit versus Linux,
the other two (Tsit5 `A -> B` max errors, 7.887e-12) differ in the last bit (1.1e-16).

## Phase 2 — pilot results (`phase2-pilot-v1`)

Protocol: `docs/BENCHMARK_PROTOCOL.md`; config `configs/phase2_pilot.json`, frozen in commit
`01b179e` before any test evaluation. Training runs at `01b179e`; reference baselines
recomputed at `4f0e11d` after a bug fix (D-0022). Outputs: `artifacts/phase2/`
(`summary.json`, per-run `results_*.json` with histories, `phase2_pilot_results.png`).
0 failed runs out of 70 trained models (40 BIRN; learning-rate grid included). Test metrics, mean ± SD over 3 seeds:

| Task (metric) | BIRN | BIRN-Linear | Neural baseline | Linear reference | Trivial |
|---|---|---|---|---|---|
| XOR (accuracy ↑) | **0.825 ± 0.001** | 0.498 ± 0.006 | MLP-16 0.985 ± 0.001 | logistic 0.557 | majority 0.494 |
| Friedman #1 (R² ↑) | 0.722 ± 0.021 | 0.713 ± 0.001 | MLP-16 0.932 ± 0.005 | ridge 0.710 | mean −0.007 |
| Delay-3 (NRMSE ↓) | 0.575 ± 0.016 | 0.664 ± 0.012 | GRU-4 0.039 ± 0.001; GRU-16 0.011 ± 0.001 | ridge 10 lags 0.003 | mean 1.000 |
| NARMA-10 (NRMSE ↓) | 0.684 ± 0.015 | 0.700 ± 0.005 | GRU-4 0.566 ± 0.010; GRU-16 0.331 ± 0.026 | ridge 10 lags 0.599 | mean 1.003 |

Parameters: BIRN/BIRN-Linear 69 (XOR), 101 (Friedman), 65 (sequence); MLP-16 65/193;
GRU-4 81; GRU-16 897. Mean training time per run: BIRN 67–163 s, MLP/GRU 3–4 s
(~20–50× cheaper). Solver check (same parameters, Tsit5 rtol 1e-9): max output difference
3.1e-5 (static) and 2.7e-6 (sequence); no metric changed in the reported digits.

**Gate (pre-registered):** passed — BIRN beats the trivial baseline on all four tasks.

### Interpretation (pilot scale; 3 seeds; short budgets)

- **H1, weak form — supported at toy scale.** The kinetics supply learnable nonlinearity:
  on XOR the linear-motif ablation stays at chance (0.498) while BIRN reaches 0.825 with the
  same parameter count, encoder and readout.
- **But the nonlinearity is weak.** On Friedman #1, BIRN (0.722) ≈ BIRN-Linear (0.713) ≈
  ridge (0.710); the MLP reaches 0.932. Consistent with the near-linear behaviour of
  mass-action networks at small concentrations (`docs/MATHEMATICS.md` §8).
- **Temporal tasks: BIRN learns, but poorly.** It beats the mean predictor, and the
  nonlinear motif helps on Delay-3 (0.575 vs 0.664), but a ridge on 10 input lags solves
  Delay-3 exactly (0.003) and beats BIRN on NARMA-10 (0.599 vs 0.684); a parameter-matched
  GRU-4 is far better on both. A chain of 4 CSTRs has smooth, fading memory kernels and
  represents a sharp delay poorly.
- **Optimization was not finished.** Best validation steps for BIRN were often near the end
  of the budget (e.g. XOR 1050–1250 of 1500), so these are budget-limited results, not
  capacity limits. Equal budgets were applied to all models.
- **Cost.** Adaptive integration makes BIRN training ~20–50× slower than MLP/GRU here.

### Negative results and limitations found in Phase 2

- Fixed-step RK4 diverged during training because learned doses made the system stiff
  (NaN at step 352 in calibration); training now uses adaptive Tsit5 (D-0020).
- At initialization the nonlinear motif is nearly affine (relative deviation 2.7e-4–5.9e-4).
- A broadcasting bug made the first reference-baseline numbers wrong; found from an
  implausible value, fixed with shape-checked metrics (D-0022).
- Pilot limitations: one topology per setting, N = 4, small LR grid, three seeds, budgets
  set from validation-only calibration for wall-time reasons.

## Open items (next steps, in order)

1. Carlos: make the GitHub repository private (or approve a sanitized master spec), push
   `main`, `feat/reactor-core`, `feat/trainable-networks`; open PRs; first CI run.
2. Carlos: on `feat/trainable-networks`, `pip install -e ".[dev]"` (adds scikit-learn) and `pytest -q` (95 tests).
3. With web access: verify `docs/LITERATURE.md`, prior-art search, audit OSF 5DQWG.
4. Phase 3 candidates (matched budgets, new experiment IDs): longer training; concentration
   scale / encoder initialization ablation; N = 1, 4, 8, 16 with matched states; passive +
   directed topologies; monolithic CRN control; Neural ODE baseline.
5. Recommended early go/no-go before Phase 4: synthetic data from a known SEI/inactive-Li
   reaction mechanism (or authorized kMC); test whether BIRN-Physics beats a GRU with few
   trajectories and under extrapolation, where it should have a structural advantage.
