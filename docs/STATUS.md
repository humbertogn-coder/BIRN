# Status

_Last updated: 2026-12-08 (Phase 0 scaffold)._

## Current phase

Phase 0 — setup. Repository skeleton, packaging, CI definition and project documents created
in the cloud workspace. No numerical code yet.

## Environment inspected (2026-12-08)

| Item | Finding |
|---|---|
| Agent workspace | Linux cloud VM, 2 CPU cores, 7.8 GiB RAM, no GPU, Python 3.13.18 |
| Carlos's computer | Windows x64 (device `humbertogn`); Anaconda present; no folder connected to the session |
| GitHub | Not linked to the session; `gh` not authenticated; no remote configured |
| JAX stack | jax/jaxlib 0.12.1, diffrax 0.7.2, equinox 0.13.8, optax 0.2.9 — import, solve and `jax.grad` smoke test passed on CPU |
| Python constraint | JAX 0.12.1 requires Python >= 3.12; Windows CPU wheel exists for cp312 (D-0003) |
| Web access | Not available in this session — literature and dataset checks deferred (D-0007) |

## Open items

- Create private GitHub repository `BIRN` and push (requires Carlos).
- Verify literature references and run the prior-art search.
- Audit the public Li-metal dataset (OSF 5DQWG): licence, fields, cycle accounting.
- Confirm a clean install on Carlos's Windows/Anaconda machine.
