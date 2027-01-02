# forecast-v2 development scripts (exploratory)

Run from this folder with the project environment. They use only the forecast-v1 cells
(`common.DEV_SPLITS`); outputs go to `artifacts/forecast/forecast-v2/dev/` (Git-ignored).
Results are summarised in `docs/FORECAST_V2_PROTOCOL.md` §3.

| Script | Purpose |
|---|---|
| `a_oracle.py MODEL SEED` | train with the v1 configuration; compare forecast latents with latents fitted to the full trajectory |
| `b_features.py` | two-stage proxy (regress full-trajectory latents on candidate features); found uninformative |
| `c_encoder.py FEATURES SEED [MODEL] [overrides]` | end-to-end training with other encoder features (`base`, `dvpca6`, `dvpca1`, `extra`, `proto`, `true`) and configuration overrides (`ema=0.995`, `enc_l2=0.001`, `clip=1`) |
| `d_ensembles.py` | ensembles of the v1 final forecasts on the development cells |
| `e_sbi.py N JITTER HIDDEN REAL_WEIGHT SEED` | encoder trained on cells simulated by the fitted hybrid |
| `knee_scan.py` | largest within-segment capacity drops per split |
