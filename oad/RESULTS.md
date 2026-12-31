# OAD results

An unsupervised autoencoder learns what the coastal ocean normally looks like from 22
years of MODIS satellite imagery, and scores how badly it reconstructs each region each
day. This page says what that score can and cannot do. The checkpoint used everywhere is
`ae_3d_l32_c4_t4_s42_mae070`: a 3D convolutional autoencoder with a 32-number latent state,
trained with 70% of pixels hidden.

**In short:**
- The score can be forecast a week ahead with modest skill (R² 0.10–0.26 in the five
  regions) and not at two weeks. How that compares with PCA and climatology is **not
  settled**: the comparison below has known problems and has not been re-run.
- It follows *Pseudo-nitzschia* cell counts modestly at one offshore mooring (Spearman
  0.28). Its link to the toxin there is not significant on ranks.
- It does not improve the beach toxin forecast
  ([`../docs/PIPELINE_DEEP_DIVE.md`](../docs/PIPELINE_DEEP_DIVE.md), part 3).
- About a quarter of its variance goes with cloud cover.

Longer versions, with the early smoke runs, are at commit `aa761b33` (this file and
`oad/OAD_STORYLINE.md`).

## Known problems with the forecast comparison (found 2026-11-24, not re-run)

Read these before quoting any R² on this page or in the paper drafts, which predate them.

1. **The PCA and plain-autoencoder zeros probably come from the test.** It fits
   `Lasso(alpha=0.1)` on unscaled scores (`src/evaluate.py`,
   `scripts/08_multistep_forecast.py`). When the covariance between a series and its
   lags is below the penalty, Lasso sets every coefficient to 0 and R² is about 0 at
   every lead. PCA scores at k = 32 have standard deviation 0.17–0.28 (variance at most
   0.08) and the plain 3D autoencoder 0.13–0.25, against 14–31 for the 70%-masked model
   (`RESULTS_summary_full.txt` at git tag `archive/pre-cleanup`). PCA at k = 4, whose
   scores are larger, does reach R² 0.21–0.22 in Southern OR. Baseline B1 (standard
   deviation 0.50–0.83) is shrunk by the penalty too. A fair comparison needs scaled
   scores.
2. **"Only method positive in every region" is false.** At a 7-day lead the
   40%-masked 3D model (0.15–0.28) and the 50%- and 70%-masked 2D models (0.01–0.10 and
   0.06–0.31) are also positive in all five regions (`E4_multistep.parquet`, same tag).
   What the table shows is that only some masked autoencoders are.
3. **The test years are not unseen.** The autoencoder trains on a random 80% of frames
   from all years (`split_frames` in `src/train.py`). The forecast test is the last 20%
   of each score series, from about May 2022 for `mae070`, not "2019+".
4. **The 70% mask ratio was chosen with this same test.**
5. **Each method forecasts its own score,** so the R² values are not for one shared
   target, and composites 7 days apart still share one day of input.
6. **The score is not z-scored.** It is the mean per-pixel reconstruction error in the
   region (`src/regions.py::aggregate_to_regions`); the exported `mae070` scores have
   regional means of 12–28.
7. **Leads count frames, not days.** 2003–2008 has about 45 frames a year, roughly 8 days
   apart, so there a "7-day" lead is about 56 days. In SW Washington 17% of the training pairs
   and 9% of the test pairs at lead 7 are not 7 days apart. The script also drops the last usable
   target. Before a re-run, pair frames by date and use `range(max_lag, n - h + 1)`.
8. **Climatology baselines B1 and B2 do not wrap around New Year**
   (`src/baselines.py::_doy_climatology`): January 1 is compared with January 1–17 only, never with
   late December, which handicaps them slightly. Before a re-run, add
   `diff = np.minimum(diff, 366 - diff)`.

## Forecasting the score itself

Each method's own regional score is predicted from its last four values and tested on the
last 20% of the series. Each frame is an 8-day composite, so frames a day apart share 7 of
8 days of input: the one-day R² of 0.87–0.93 is mostly that overlap. Leads of a week or
more are the ones to read.

`AE_3d_l32_t4_mae070` R² decay vs lead time (`scripts/08_multistep_forecast.py`):

| Lead (frames) | Overall | Olympic | **SW Washington** | Central OR | Southern OR |
|---|---:|---:|---:|---:|---:|
| **1** | +0.89 | +0.90 | **+0.87** | +0.89 | +0.93 |
| **7** | +0.10 | +0.19 | **+0.15** | +0.18 | +0.26 |
| 14 | −0.13 | −0.08 | +0.05 | +0.05 | −0.02 |
| 28 | −0.12 | −0.10 | +0.03 | 0.00 | −0.07 |
| 56 | −0.26 | −0.15 | −0.02 | −0.09 | −0.25 |

Against the baselines at 7 days (read with the known problems above):

| Method | Overall | Olympic | **SW Washington** | Central OR | Southern OR |
|---|---:|---:|---:|---:|---:|
| **AE_3d_mae070** | **+0.10** | **+0.19** | **+0.15** | **+0.18** | **+0.26** |
| AE_3d_mae050 | −0.16 | −0.17 | +0.08 | +0.07 | +0.13 |
| **B2** (multivar climatology) | −0.12 | −0.18 | −0.10 | −0.15 | −0.06 |
| **B1** (chl climatology) | 0.00 | 0.00 | 0.00 | −0.03 | +0.05 |
| **B3T_pca_k32_t4** | 0.00 | −0.01 | −0.13 | 0.00 | 0.00 |

At 7 days the climatology baselines that did well at one day collapse (B2 is negative
everywhere, B1 near 0). The PCA row is probably an artifact of the test.

**How much to hide.** The 3D model's one-day R² in SW Washington was higher with more
pixels hidden (also inflated by the overlap):

| Method | R² | CIΔ vs matched-k PCA |
|---|---:|---|
| **AE_3d_l32_t4_mae070** | **+0.8683** | **[+0.919, +1.046]** |
| **AE_3d_l32_t4_mae040** | **+0.8657** | **[+0.919, +1.041]** |
| AE_3d_l32_t4_mae050 | +0.8433 | [+0.884, +1.023] |
| AE_3d_l32_t4_mae030 (prior headline) | +0.7144 | [+0.768, +0.890] |
| B2_multivar_zscore (best baseline) | +0.7135 | — |
| AE_2d_l32_mae050 | +0.6809 | [+0.829, +0.953] |
| B1_chla_zscore | +0.6508 | — |
| AE_2d_l32_mae070 | +0.5144 | [+0.648, +0.795] |

The PCA intervals are not valid until the test is re-run. Without hiding, the 3D
autoencoder scored about 0 in every region (−0.0004 to −0.036), against +0.16 to +0.71 at
30% hidden. Climatology won or tied the one-day test in most regions of that first run
(B2 +0.77 against +0.16 in the overall region).

## Cloud cover

`scripts/07_cloud_confound.py` Pearson r between OAD score and in-region
valid-pixel fraction (high |r| ⇒ score is partly tracking clouds):

| Method | SW Washington r | Notes |
|---|---:|---|
| **AE_3d_l32_t4_mae070** (headline) | **+0.49** | borderline (just under 0.5 flag) |
| **AE_3d_l32_t4_mae050** | **+0.44** | **cleanest MAE-3D variant** |
| AE_3d_l32_t4 (no MAE) | +0.53 | worse than MAE variants |
| AE_2d_l32_mae070 | +0.51 | similar |
| B3_pca_k4 (worst PCA) | +0.75 | strongly confounded |
| B1_chla_zscore | −0.31 | clean (slight negative) |
| B2_multivar_zscore | −0.20 | clean |

The more of SW Washington the satellite can see, the higher the score, which explains about
24% of its variance (Olympic Coast r = +0.46, about 21%). That is less than for PCA with 4
components and more than for climatology. Anything that uses the score should carry the
valid-pixel fraction beside it; DATect does.

`mae050` is slightly less tied to cloud (r = +0.44) but loses its skill at 7 days in two of
the five regions, so `mae070` is the checkpoint used.

## Check against a mooring

The NEMO mooring off Washington (47.97°N 124.97°W) measured *Pseudo-nitzschia* cells and
particulate domoic acid in 2016–2018 (Moore et al. 2021). It sits inside the Olympic Coast
region, so that region's score is the fair comparison. Counts and toxin have a few very
high days, so the rank correlation (Spearman) is the one to quote:

| Olympic Coast score against | Spearman | p | Pearson |
|---|---:|---:|---:|
| *Pseudo-nitzschia* cells (76 samples) | **+0.28** | 0.016 | +0.46 |
| Particulate domoic acid (90 samples) | +0.19 | 0.07 | +0.34 |

Median cell density rises 5.1 → 6.4 → 7.6 ×10⁴ across thirds of the score. This is one
mooring and 76 samples, and the claim should stay that size. Pearson for all three regions:

### OAD score vs ESP Pseudo-nitzschia cell density (76 samples, 2016–2018; mae070)

| OAD region | r | 95% CI | p |
|---|---:|---|---:|
| **Olympic Coast (WA)** | **+0.458** | [+0.17, +0.66] | 3.2×10⁻⁵ |
| SW Washington / Long Beach | +0.314 | [+0.10, +0.50] | 5.8×10⁻³ |
| Overall WA-OR-NCA envelope | +0.123 | [−0.11, +0.34] | 0.29 |

### OAD score vs ESP particulate domoic acid (90 samples, 2016–2018; mae070)

(The paper drafts use 87 daily values and report Pearson +0.33 and Spearman +0.16; the
difference in N was not resolved.)

| OAD region | r | 95% CI | p |
|---|---:|---|---:|
| **Olympic Coast (WA)** (reported) | +0.339 | [+0.02, +0.54] | 1.1×10⁻³ |
| SW Washington / Long Beach | +0.351 | [+0.15, +0.53] | 6.8×10⁻⁴ |
| Overall WA-OR-NCA envelope | +0.214 | [+0.04, +0.37] | 4.3×10⁻² |

*(`Pn` cell density = sum of all four SHA species probes auD1+muD1+frD2+pung1,
pung1 missing→0; pDA = cELISA DA concentration. Pearson on raw values, bootstrap
95% CI, 2,000 resamples, seed=42 — same pipeline that reproduced the mae050
numbers exactly.)*

## The data and the runs

| | |
|---|---|
| Imagery | MODIS Aqua chlorophyll-a, Kd490, fluorescence, SST; 41–49°N, 120.8–131°W (the paper drafts say 122–127°W); 0.025° grid, 321 × 409 |
| Frames | 4,692 daily rolling 8-day composites, 2003–2024: about 45 a year in 2003–2008, none in 2009–2011, daily from 2012 |
| Model input | 4 channels × 4 frames × 64 × 64 patches; cloudy and land pixels are left out of the loss |
| Score | Mean per-pixel reconstruction error over the region's mask, not standardized |
| Checkpoints trained | 30: five latent sizes, five channel sets and five hiding ratios, each in 2D and 3D |

The score rises every June to August and falls in winter, and is higher during the
2014–2016 marine heatwave.

**Limits.** One seed; regions drawn by hand; the only field check is one mooring; MODIS
Aqua is near the end of its life, so live use would need recalibration to a successor.
