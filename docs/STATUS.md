# Status

_Last updated: 2026-12-08 — Phase 0 scaffold and Phase 1 minimum engine._

## Summary

| Phase | State |
|---|---|
| 0 — Setup and prior art | Partially complete: repository, packaging, docs, CI file. **Open:** GitHub remote, literature verification, public data audit, Windows install check. |
| 1 — Mathematical core | Minimum engine implemented and verified on CPU/float64 (74 tests pass). **Open:** tanks-in-series convection, additional kinetics, fresh Windows install. |
| 2+ | Not started. No training on real tasks, no baselines, no battery data. |

No claim is made that BIRN learns, beats any baseline, predicts coulombic efficiency, or is
novel. Phase 1 only shows that the balances, solvers and gradients are numerically correct
on reference problems.

## Environment inspected (2026-12-08)

| Item | Finding |
|---|---|
| Agent workspace | Linux cloud VM, 2 CPU cores, 7.8 GiB RAM, no GPU, Python 3.13.18 |
| Carlos's computer | Windows x64 (device `humbertogn`); Anaconda present; no folder connected to the session |
| GitHub | Not linked to the session; `gh` not authenticated; no remote configured |
| JAX stack | jax/jaxlib 0.12.1, diffrax 0.7.2, equinox 0.13.8, optax 0.2.9 (`requirements-verified.txt`) |
| Python constraint | JAX 0.12.1 requires Python >= 3.12; Windows CPU wheel exists for cp312 (D-0003) |
| Web access | Not available — literature and dataset checks deferred (D-0007) |

## Phase 1 — what exists

`stoichiometry`, `kinetics` (mass action), `transport` (passive + directed), `topology`,
`reactors` (batch, constant-volume CSTR, multi-compartment, accounting counters),
`solvers` (RK4, Tsit5, Dopri5, Kvaerno5), `motifs`, `provenance`. Equations:
`docs/MATHEMATICS.md`.

## Phase 1 — measured results

Source: `python examples/phase1_reference_checks.py` at commit `a73a0b7` (clean tree),
float64, CPU, 2026-12-08T20:32Z. Outputs in `artifacts/phase1/` (not in Git;
regenerate with the command). Test suite: **74 passed** in ~39 s.

**Fresh-install check (2026-12-08):** clone of the Git bundle at `7c62aad`, new Python
3.12.16 virtual environment, `pip install -e ".[dev]"` → ruff clean, 74 passed, example
reproduced; all metrics in `metrics.json` identical to the Python 3.13 run except
wall-clock timings.

Predeclared tolerances (`tests/tolerances.py`): analytic `atol 1e-7, rtol 1e-5`;
invariants `1e-8` (`1e-12` for the round-off test); gradients `rtol 1e-6, atol 1e-9`.

| Check | Setting | Result |
|---|---|---|
| `A -> B` vs analytic, max abs error | Tsit5, rtol 1e-10 | 7.9e-12 (116 steps) |
| | Dopri5, rtol 1e-10 | 1.2e-11 (121 steps) |
| | Kvaerno5, rtol 1e-10 | 5.4e-9 (105 steps) — see D-0015 |
| | RK4, 200 substeps / 0.1 time units | 8.9e-16 |
| RK4 observed order | h = 0.5 … 0.0156, `k = 1.5` | 4.46, 4.23, 4.11, 4.06, 4.03 (→ 4) |
| `A + B -> P` (`a0 ≠ b0`) | Tsit5 | max error 6.0e-11; moiety drift 4.4e-16 |
| CSTR `A -> B` transient | Tsit5 | max error A 7.0e-11, B 8.2e-11; steady state reproduced |
| Two compartments, `V = 1, 3`, passive | Tsit5 | max error 1.9e-11; total-amount drift 1.8e-15 |
| Memory motif, 4-compartment ring + directed chain, `V = 1, 2, 0.5, 1.5` | Tsit5 | total-moiety drift 6.7e-16; min concentration (t > 0) 2.7e-4 |
| Same, coarse RK4 (dt = 0.1) | RK4 | drift 8.9e-16 **but** max deviation from Tsit5 4.2e-2 |
| Open 2-compartment motif with feed | Tsit5 + counters | species-balance residual 1.4e-15 |
| Autodiff vs central FD (h = 1e-6), 16 raw parameters | RK4, 50 substeps | max rel. error 4.9e-8 |
| Adaptive vs fine-step gradient | Tsit5 vs RK4 400 | max rel. error 1.2e-9 |
| Analytic sensitivity `∂c_A/∂raw_k` | Tsit5 | passes `rtol 1e-6` (test) |
| Recovery of `k = 0.7` from noiseless data | Adam, 500 steps | rel. error < 1e-3 (test) |

Timing (after JIT compilation, single `A -> B` solve, 41 outputs): Tsit5 0.085 ms,
Dopri5 0.092 ms, Kvaerno5 1.6 ms, RK4 (8000 steps) 0.25 ms. Compilation 0.15–1.4 s.
Timings are from a shared 2-core VM and are indicative only.

## Negative results and limitations found

- **Conservation is not accuracy.** Any Runge–Kutta method preserves linear invariants
  exactly, so a tiny drift does not validate the solution. A coarse RK4 run conserved to
  8.9e-16 while deviating by 4.2e-2. Accuracy must be checked against references or
  tolerance sweeps.
- **Kvaerno5** was ~700x less accurate than the explicit methods at the same `rtol` on the
  non-stiff reference and ~19x slower per solve. Not needed so far.
- **`positive(raw, floor)`** saturates to exactly `floor` in floating point for very
  negative raw values; gradients there vanish (softplus slope ~ 0). Relevant for Phase 2
  initialization.
- Three tests failed on the first run because of test-construction/documentation errors;
  corrected without loosening tolerances (D-0019).
- Not yet tested: float32 behaviour, stiff kinetics, long horizons, large networks
  (N > 4), Windows native install (Linux only so far, Python 3.12 and 3.13).

## Open items (next steps, in order)

1. Carlos: create the private GitHub repository `BIRN`, import the bundle, push; CI then
   runs for the first time.
2. Carlos: fresh install on Windows/Anaconda (`python=3.12`) and run tests + example.
3. Phase 0 completion (needs web access): verify `docs/LITERATURE.md`, prior-art search,
   audit OSF 5DQWG (licence, fields, cycle accounting) without committing data.
4. Phase 2 design note: input encoding `u(t)` (piecewise-constant feed or source terms),
   readout, batching/masks, `ReactorNetwork` API; then XOR / nonlinear regression and a
   delay task with persistence/MLP/GRU baselines.
