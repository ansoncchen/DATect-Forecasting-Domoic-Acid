# Error band on the forecast line, and the one-model test

The regression line gives one number per forecast. This adds an 80% band
around it from the model's own past errors (split conformal prediction), and
uses the same errors to ask whether a separate spike classifier is still
needed. The protocol below was committed before any holdout row was scored.

Code: `forecasting/conformal.py`, `scripts/eval/conformal_band_eval.py`,
`tests/test_conformal.py`. Results: `results/conformal_band/`.

## How the band is built

- **Errors on the log1p scale:** `log1p(actual) - log1p(forecast)`. A miss of
  5 ug/g matters more at 3 than at 80, so the band is narrow when DA is low and
  widens multiplicatively when it is high.
- **Past only:** a forecast for date *t* (anchor *t - 7*) is calibrated by earlier
  forecasts whose measurement is dated on or before the anchor, the same
  cut-off the model uses. `tests/test_conformal.py` rewrites every later
  measurement and checks that the band does not change.
- **One rule for every site:** errors are pooled across sites.
- **Band:** the forecast shifted by the conformal quantiles of those errors
  (ranks floor((n+1)a/2) and ceil((n+1)(1-a/2)), a = 0.2), floored at 0. At
  least 30 past errors are required; earlier rows get no band.
- **P(DA >= 20):** the share of past errors that would carry this forecast to
  20 or above.

## Inputs

One chronological retrospective over every real DA measurement, a step of
`scripts/eval/golden_baseline.sbatch`:

    python scripts/eval/chronological_eval.py --window 2003-01-01:2026-11-30

Its 2019-2023 rows must equal the committed headline predictions exactly
(`parity_with_committed` in `band_eval.json`).

## Declared protocol

**Chosen on validation [2019-01-01, 2022-01-01) only:**

1. **Band variant** among six: error window = most recent 250, most recent 500
   or all past errors; with or without Mondrian calibration (errors only from
   forecasts in the same predicted category [0,5) [5,20) [20,inf), falling
   back to all categories while one has fewer than 30). Among variants whose
   80% coverage is within 0.03 of 0.80, the lowest mean interval score (log1p
   Winkler score) wins; if none is within, the closest coverage.
2. **Alert threshold** on P(DA >= 20): the smallest threshold whose validation
   quiet-week alarm rate does not exceed the deployed hybrid alert's
   (classifier p >= 0.10 or forecast >= 12), so both alerts cost the same.

**Scored once on the holdout [2022-01-01, 2024-01-01):**

- Coverage of the 80% band overall, by predicted category, by site and at
  onsets; median width. Coverage at 50% and 90% as a calibration check.
- **One-model test.** Onsets are rows whose last value known at the anchor is
  below 20 and whose measurement reaches 20; quiet weeks are the other
  below-20 rows. The band replaces the pooled spike classifier only if all three hold:
  - the paired-bootstrap 95% CI (10,000 row resamples) of onset AUC, band
    P(DA >= 20) minus classifier probability, has a lower bound above -0.05;
  - the band alert catches at least the hybrid alert's onsets minus one;
  - at a quiet-week alarm rate at most 2 points above the hybrid alert's.

  Otherwise the classifier stays as a separately reported second output (the
  spike alert), and the band supplies the line's uncertainty and categories.

Onsets are the primary metric, so the rule leans toward keeping the
classifier: the band must be shown not to be clearly worse, not merely fail to
be shown worse.

## Known before the holdout was scored

On validation, from the committed headline predictions: the classifier ranks
onsets with AUC 0.874 (hybrid alert: 27 of 34 onsets, 15.0% of quiet weeks
alarmed), and the regression line itself with AUC 0.752. Pooled errors make
P(DA >= 20) rise with the forecast, so without Mondrian calibration the band
ranks onsets almost exactly as the line does (only the error set changes over
time); the classifier is expected to win.
The holdout classifier AUC (0.773) was already reported; the band's holdout
numbers were not computed before this commit.

## Results

### Current (`da845546`, 2026-12-31)

`6dba3e83` left the model only past toxin results and the calendar
([`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md), "Past toxin results and the calendar only"),
which changes the forecasts and so their errors. The band was re-calibrated with the protocol
above, unchanged. The dataset then grew to November 2026, and Hyak job 44993793 repeated the run:
3,949 forecasts, whose 635 validation and 420 holdout rows equal the committed headline predictions
exactly. The choice made on validation is the same.

| Error window | Mondrian | 80% coverage | Interval score (log1p) |
|---|---|---:|---:|
| 250 | no | 0.814 | 3.634 |
| **250** | **yes** | **0.798** | **3.511** |
| 500 | no | 0.828 | 3.615 |
| 500 | yes | 0.808 | 3.534 |
| all | no | 0.740 | 3.830 |
| all | yes | 0.756 | 3.608 |

Four variants are within 0.03 of 0.80; the rule again picks the lowest interval score, the most
recent 250 errors with Mondrian calibration. The alert threshold is P(DA >= 20) >= 0.072 (22.2%
of validation quiet weeks; hybrid alert 22.6%).

| Nominal | Validation (N = 635) | Holdout (N = 420) | New years, 2024 to November 2026 (N = 428) |
|---:|---:|---:|---:|
| 50% | 0.515 | 0.510 | 0.477 |
| **80%** | **0.798** | **0.812** | **0.762** |
| 90% | 0.907 | 0.917 | 0.874 |
| Median width of the 80% band | 11.5 µg/g | 16.8 µg/g | 10.2 µg/g |

Holdout coverage by predicted category: 0.791 below 5 (N = 163), 0.836 from 5 to 20 (N = 189),
0.794 from 20 up (N = 68). By site it is still uneven: 0.51 at Gold Beach, 0.49 at Newport,
0.75–0.96 at the other sites with more than two rows. At onsets the band contains the
measurement 12 times in 27 (0.44).

On the new years, which no choice used, the band is a little too narrow: 0.807 below 5 (N = 270), 0.670 from 5
to 20 (N = 97), 0.705 from 20 up (N = 61); 0.40 at Newport and 0.57 at Gold Beach; 5 of 20 onsets.

**One-model test: the classifier stays.** On the holdout the band's P(DA >= 20) >= 0.072 catches
17 of 27 onsets at 42.9% quiet alarms (hybrid alert: 20 at 38.3%); onset AUC 0.687 vs 0.710,
difference −0.024 [−0.120, +0.068]. All three conditions fail: the interval's lower bound is
below −0.05, 19 onsets were required, and the alarms are 4.6 points higher where 2 were allowed.
On the new years the band catches 11 of 20 onsets at 16.1% (hybrid alert: 18 at 25.1%), AUC 0.737 vs 0.884.

### Earlier runs

The same protocol was run four times before, and the classifier stayed each time. The long
tables of the first two are at `git show aa761b33:docs/ERROR_BAND.md`.

| Run | Chosen variant | Holdout 80% coverage | Band's onsets caught (hybrid alert) | Onset AUC, band − classifier |
|---|---|---:|---|---|
| `595ab4a4`, per-site configuration | 500 errors, no Mondrian | 0.802 | 16 (19) | −0.027 [−0.126, +0.067] |
| `1c9206c6`, random forest | 250 errors, Mondrian | 0.812 | 17 (20) | −0.068 [−0.179, +0.036] |
| `edf64987`, training rows with a last value | 250 errors, Mondrian | 0.807 | 16 (19) | −0.088 [−0.201, +0.021] |
| `6dba3e83`, past toxin results only | 250 errors, Mondrian | 0.809 | 17 (20) | −0.021 [−0.116, +0.070] |

## Serving

The dashboard shows this band with every forecast (`backend/band.py`):

- **Error history:** `results/chronological/chronological_regression_ensemble_20030101_20261130.parquet`,
  the all-years run above (the end is `config.DATASET_END`; without the file no `ensemble` forecast is served). A forecast anchored at *t* is calibrated by the rows of that
  run measured on or before *t*, exactly as `past_residual_bands` selects them;
  `tests/test_conformal.py` checks every banded forecast against
  `band_predictions.parquet`: the same errors and P(DA >= 20), and edges equal to within
  1e-12 (`expm1`/`log1p` differ in the last bits across platforms).
- **Variant:** read from `band_eval.json` (`selection.chosen`).
  `backend/band.py` keeps one error history per predicted category and selects errors
  exactly as `past_residual_bands` does: same-category errors known by the anchor if
  there are at least 30, else all errors, then the most recent 250. It lives in
  `backend/` rather than `forecasting/` because the band is computed per request, not
  stored, and `forecasting/` is part of the precomputed store's config hash. A forecast
  with fewer than 30 earlier errors (before about 2006) gets no band.
- **The darker band** is the 50% one from the same errors (`INNER_COVERAGE`), computed when served:
  half of results land inside it. Its past coverage is in the table above. The daily update's files hold
  the 80% band only, so the API adds it to them.
- **Category chances** (`forecasting.conformal.category_probabilities`) spread the same
  errors over [0,5) [5,20) [20,40) [40,inf); they are the line's, not the alert's.
- **Keep it current:** the history holds the engine's own forecasts, so it must be
  regenerated (a golden run) whenever the engine's predictions change.
