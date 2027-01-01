# Integration map

_Inspected 2027-01-01 for the library consolidation (D-0057). Sources: the cloud checkout, Carlos's
local clone and `origin` after `git fetch`. No remote URL with credentials was found._

**Selected base: `feat/electrochem-reactors` @ `1bdb9be`.** Every other branch is its ancestor, so one
branch contains the whole history and nothing has to be merged. New work is on
`feat/library-consolidation`.

Checks used:

```bash
git merge-base --is-ancestor <branch> 1bdb9be      # true for all 20 other branches
git rev-list --left-right --count origin/main...origin/feat/physarum-self-repair   # 0  53
```

## Baseline on the selected base

| Check | Result |
|---|---|
| `python -m pytest -q` | 394 passed, 0 failed, 0 skipped, 429 s, exit code 0 |
| `python -m ruff check .` | all checks passed |
| Platform | Linux x86_64, Python 3.13.18, JAX 0.12.1, 2 CPU cores |
| Legacy failures | none |

Tests were run on the selected base only. Its suite includes the tests of every ancestor. The older
tips were not rerun one by one.

## Branches

"Commits" counts commits ahead of `main`. "Remote" is the state seen on `origin`.

| Branch | SHA | Commits | Modules added | Remote | Decision |
|---|---|---|---|---|---|
| `main` | `90db324` | 0 | package scaffold | yes | ancestor, included |
| `feat/reactor-core` | `22d9482` | 4 | `stoichiometry`, `kinetics`, `transport`, `topology`, `reactors`, `solvers`, `motifs`, `provenance` | yes | included; the physical core |
| `feat/trainable-networks` | `3136254` | 9 | `network`, `training`, `metrics`, `encoding`, `readout`, `tasks`, `baselines` | yes | included; low-level learners |
| `feat/phase3-comparisons` | `083ac36` | 13 | `equivalence` | yes | included |
| `feat/quickfix-readout-inputs` | `0677c41` | 16 | closed-form readout | yes | included; `ridge_fit` is reused |
| `feat/fair-comparison` | `12348a8` | 19 | experiment only | yes | included as research |
| `feat/physics-gonogo` | `397db22` | 21 | `physics`, `synthetic_li_metal` | yes | included as research (draft) |
| `feat/sakuu-forecast` | `6a84ade` | 23 | experiment only | yes | included as research |
| `explore/reactor-zoo` | `38a5836` | 26 | exploration only | yes | included as research |
| `feat/trainable-pfr` | `51f8b43` | 28 | experiment only | yes | included as research |
| `docs/literature-search-2026-12-10` | `8601326` | 29 | documents | yes | included |
| `feat/plant-units` | `e96d531` | 30 | `plant` exact units | yes | included; the signal core |
| `feat/plant-phase2-3` | `f7168e7` | 32 | `plant.models`, `plant.reaction` | yes | included; models stay research |
| `feat/aging-physics` | `6b3fca8` | 34 | `aging` | yes | included as research |
| `feat/interrogation` | `1ca2765` | 37 | `interrogation` | yes | included as research |
| `feat/criticism` | `b409c4a` | 40 | `criticism` | yes | included as research |
| `feat/hybrid` | `787844a` | 43 | `hybrid` | yes | included as research |
| `feat/forecast` | `934ed6c` | 49 | `forecast` | yes | included as research |
| `feat/physarum` | `da9122e` | 51 | `physarum` | yes | included as research |
| `feat/physarum-self-repair` | `7bccd12` | 53 | `recovery` | yes | included as research |
| `feat/electrochem-reactors` | `1bdb9be` | 57 | `electrochem` | **no** | **selected base** |

## Gaps and differences from the brief

- The brief could not find `feat/electrochem-reactors`. It exists in the cloud checkout and, since
  2027-01-01, in the local clone (imported from a verified bundle). It is not on `origin`.
- The brief treats the electrochemistry numbers as reported. Their code, protocol and frozen
  selection are on this branch. The raw measured cells are not in Git: redistribution rights are
  unverified.
- `BIRN_Memory_Lesions.zip`, the source of the standalone memory-lesion pilot, was never received.
  The pilot is not part of the library.
- Run outputs (`artifacts/`) are ignored by Git. They exist in the cloud checkout and in the archives
  given to Carlos.
