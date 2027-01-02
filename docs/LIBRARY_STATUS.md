# Library status

_Progress file of the consolidation (D-0057, D-0058). Base `1bdb9be`, branch
`feat/library-consolidation`, version 0.1.0rc1, 2027-01-01. Local only: nothing pushed or published._

| Milestone | State | Evidence |
|---|---|---|
| M0 Recover | done | `docs/INTEGRATION_MAP.md`; baseline 394 passed, 0 failed |
| M1 Teach | done | lessons 1–3 on the existing functions |
| M2 Edit | done | `birn.lab` graphs, validator, runs, exports; lessons 4 and 5 |
| M3 Compare | done | readouts, controls, comparisons, reloadable models; `library-pulse-v1`; lesson 6 |
| M4 Consolidate | done | documentation, wheel and source archive, clean installs on Python 3.12 and 3.13; library tests confirmed on Windows |
| M5 Optional | in progress | lesson 7 done (D-0059); trainable graph parameters not started |

Commands, counts and platforms: `docs/VALIDATION.md`.

## Failures on the way

- Two typing mistakes in shell commands stopped a step; the step was repeated. No result was affected.
- Lesson 4 first reported a mean of 4.02 for the exact delay. The delay output is a held sample, centred
  half an interval earlier than an end-of-interval tank value. The moment formula now says so.
- The clean-install test found that `docs/API.md` did not mention `Episode`. Added.

## Open

- **Windows.** Still to run there: the built wheel, the full research suite and lesson 7.
- **CI.** A wheel job for Linux and Windows was added to the workflow and has never run.
- **Release decisions.** `docs/RELEASE_CHECKLIST.md`.
- **Branch.** `feat/electrochem-reactors` and this branch are not on `origin`.

## Next step

Trainable graph parameters, starting with the rate of a tank: a fit method behind the existing `trainable`
entries, gradient tests, recovery of known rates, and lesson 8 (do trained time constants improve unseen
predictions?). Lesson 7 sets the rule for it: report the interval of every fitted rate, and say when the
input cannot determine it. Start only if the maintainer wants it.
