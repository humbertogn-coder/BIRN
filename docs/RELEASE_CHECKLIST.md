# Release checklist

The candidate is local. Nothing was pushed, tagged or uploaded. The package keeps the classifier
`Private :: Do Not Upload`, which PyPI rejects.

## Done for 0.1.0rc2

- [x] Base commit and every incorporated module traced (`docs/INTEGRATION_MAP.md`)
- [x] Public imports of the base revision still work (`tests/library/test_lab_result.py`)
- [x] Eight lessons run from the installed wheel, outside the checkout, without private assets
- [x] Wheel and source archive inspected: no data, run outputs, internal notes or absolute paths
- [x] Numerical checks, causality, conservation and the model round trip pass (`docs/VALIDATION.md`)

## Decisions for the maintainer

- [ ] Confirm 0.1.0rc2 on Windows. The tests and lessons of the previous state passed there (2027-01-01);
      the training code and the built wheel were not tried
- [ ] Licence and copyright holder, including TAMU obligations
- [ ] Authors and acknowledgements, confirmed with each person. Supervision is not authorship
- [ ] Whether the public wheel keeps the research modules (`aging`, `criticism`, `interrogation`,
      `forecast`, `hybrid`, `physarum`, `recovery`, `electrochem`, `physics`). They contain code, not data
- [ ] Which documents ship with the source archive. Now it leaves out `EVIDENCE.md`, `VALIDATION.md`,
      `MATHEMATICS.md` and the research record, so some README links only work in the repository
- [ ] Whether the name `birn` is free and wanted on PyPI. Not checked: this environment has no web access
- [ ] Public wording, citation file and related-work statements after reading the sources

## Before any public step

- [ ] Audit the whole Git history for credentials, unpublished results, personal files and machine paths.
      Only the tracked tree and the archives were checked here
- [ ] If the history cannot be public, export a reviewed clean tree and keep this repository private
- [ ] Verify redistribution rights of every data set. NMC811 and Li–S files are unverified
- [ ] Remove `Private :: Do Not Upload` only after the points above
- [ ] Test the install on each platform that will be claimed
