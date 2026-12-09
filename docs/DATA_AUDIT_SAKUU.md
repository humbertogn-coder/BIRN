# Data audit — Stanford/Sakuu lithium-metal dataset (OSF 5DQWG)

_Audit date: 2026-12-09. Script: `benchmarks/batteries/sakuu_audit.py`. Manifest with
checksums: `data/manifests/manifest_sakuu_osf_5dqwg.json`. Raw and processed data are not in
Git (`data/raw/sakuu/`, `data/processed/sakuu_cycles.csv`). Numbers below come from
`artifacts/sakuu_audit/audit.json`._

## Provenance and licence

- Archive `5dqwg-osfstorage-archive.zip`, 205 175 657 bytes, sha256
  `bfcc456c86161fafd624e9e90447ff1f94a059f56b3059c98305e1d14454ad9e`, downloaded manually by
  the project lead from https://osf.io/5dqwg/.
- **Licence.** The data article (Uppaluri et al., *Data in Brief* 61 (2025) 111787,
  doi:10.1016/j.dib.2025.111787; provided by the project lead on 2026-12-09) is published
  under **CC BY-NC 4.0**. The licence of the OSF record itself is not stated in the article
  and has not been read on the OSF page. Working assumption: non-commercial use with
  attribution; no redistribution of raw or processed data from this repository.
- **Metadata from the article.** Cells manufactured and cycled by Sakuu Corp. (Neware
  cyclers); lithium-metal anode, NMC811 cathode; groups differ in number of layers,
  electrolyte design or electrode thickness (not specified per group); nominal capacities
  3.8 mAh, 1000 mAh, 1000 mAh and 327 mAh; CC-CV charge, 600 s rests, 1C CC discharge;
  cycling "at room temperature" (no chamber or temperature log is mentioned, which is
  consistent with the ≈ 24 h fluctuation found below, still a hypothesis).
- **Differences between the article and the files.** (i) Group 3: the files contain 4 cells
  charged at C/3 (cells 1, 2, 3, 7) and 3 at C/5 (cells 4–6); Table 1 states the opposite
  counts. (ii) Group 4: charging ends at ≈ 0.10C in the files; Table 1 gives a 0.05C cutoff.
  (iii) Cycle counts are 329–844 in the files; the text says ≈ 250–650. (iv) G2_Cell3 reaches
  4.82 V in at least one cycle (cutoff 4.3 V). With nominal capacities the charge rates are
  0.20, 0.33 and 0.49C and the end-of-charge currents 0.048C (G1) and 0.020C (G2, G3),
  matching Table 1.
- **Prior work on the same data.** The authors cite their own study on clustering and
  predicting early capacity-fade trajectories for these cells (ref. [6] of the article,
  under review in 2025). Phase 4b is therefore not a new task; no comparison is made.

## Contents

23 cells in four groups; two files per cell: per-cycle capacities
(`*_capacity_degradation.mat`: charge capacity, discharge capacity, equivalent cycle) and
per-cycle time series (`*_Data.mat`: time, voltage, current, capacity, step ID, SoC; 30 s
sampling). Units differ by group (mAh/mA in G1 and G4, Ah/A in G2 and G3); the audit converts
everything to Ah/A. The two file types agree exactly (max difference 0 Ah).

| Group | Cells | Capacity | Charge rate | Discharge rate | Voltage window | Cycles | Final retention |
|---|---|---|---|---|---|---|---|
| G1 | 6 | 3.7 mAh | 0.2C (3 cells), 0.5C (3 cells) | 1.0C | 3.0–4.3 V | 594–844 | 0.67–0.77 |
| G2 | 5 | 0.91 Ah | ≈ 0.22C | ≈ 1.1C | 2.8–4.3 V | 332–559 | 0.71–0.82 |
| G3 | 7 | 0.91 Ah | 0.22C (3 cells), 0.36C (4 cells) | ≈ 1.1C | 2.8–4.2 V | 329–469 | 0.55–1.03 |
| G4 | 5 | 0.31 Ah | 0.21C | 1.05C | 3.0–4.3 V | 349–514 | 0.74–0.83 |

Charging is constant current with a current taper at the end (constant-voltage step).
Total: 11 029 cycle rows. No temperature channel.

## Findings that constrain the CE benchmark

1. **Per-cycle CE is noise-dominated.** With `CE_n = Q_discharge,n / Q_charge,n`, the median
   CE is 99.79–100.05 % per cell, the robust cycle-to-cycle SD is 0.16–0.64 percentage points
   (median 0.32), and 17–61 % of regular cycles have CE > 100 %. The median inefficiency is
   only ≈ 0.15 pp, so the per-cycle noise is 1–16× the signal (median 2.5×).
2. **The fluctuation is periodic with a ≈ 24 h period** (dominant spectral peak 22–24 h, or
   its 11–12 h harmonic, in all 23 cells; cycles last 3–6 h). Discharge capacity oscillates by
   ≈ 0.5–1 % and the next charge refills it, which produces alternating CE above and below
   100 %. A daily ambient-temperature oscillation is the likely cause; this is a hypothesis
   (no temperature data in the archive).
3. **Cumulative CE over a window removes most of it.** The 20-cycle cumulative ratio
   `ΣQ_d / ΣQ_c` has a robust SD of 0.017–0.108 pp (median 0.049). Discharge `n` against the
   following charge `n+1` is similarly quiet (median 0.053 pp).
4. **Absolute CE is not accurate to better than ≈ 0.1 pp.** Two cells have a median smoothed
   CE above 100 % (G1_Cell4 100.04 %, G3_Cell4 100.06 %), which is unphysical for a full cell
   and indicates a small current/capacity offset between charge and discharge. Values above
   100 % are kept and flagged, never clipped.
5. **The information is in the end-of-life rise.** Smoothed inefficiency is flat
   (≈ 0.1–0.2 pp) for most of life and rises to > 1 pp at the capacity knee
   (`artifacts/sakuu_audit/sakuu_audit.png`, panel d). Forecasting CE from the first 20–50
   cycles therefore amounts to forecasting the knee, with 23 cells from 4 designs.
6. **Anomalies and exclusions to handle explicitly.** First cycle is a formation cycle
   (CE 86–99 %; missing in G3). 1–2 cycles per cell have missing capacities (first and/or
   last). G2_Cell3 reaches 4.82 V in at least one cycle and has abnormal cycles (smoothed CE
   down to 69 %). Three G3 cells (4–6) and G3_Cell7 show almost no fade (retention ≈ 1.0)
   and were stopped at ≈ 330–470 cycles, i.e. they are right-censored.
7. **Independent units are few.** Cells within a group are near-replicates (e.g. G1 cells 1–3);
   with 4 groups, leave-one-group-out gives 4 folds. Thousands of cycles do not make many
   independent samples.

## Consequences for the protocol (approved by the project lead on 2026-12-09, D-0031)

- Do not use raw per-cycle CE as the target. Candidates: (a) 20-cycle cumulative
  inefficiency (signed, in pp or ppm); (b) the lag-matched ratio; (c) capacity fade and knee
  onset as primary targets with smoothed inefficiency as a secondary/auxiliary output.
- Report errors against the measured noise floor (≈ 0.05 pp for the smoothed target).
- Group-held-out evaluation (leave-one-group-out and leave-one-cell-out within group),
  cell-level uncertainty, explicit handling of censored cells, formation cycles excluded.
- BIRN-Physics on this dataset would need an explicit full-cell model (lithium inventory with
  excess lithium, electrolyte depletion → knee); CE alone does not identify the mechanism
  (master spec §6.4).
