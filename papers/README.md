# Paper drafts (not published, out of date)

Three unpublished drafts, kept as a record and no longer maintained. Don't quote numbers
from them. Current numbers are in [`docs/CORRECTED_NUMBERS.md`](../docs/CORRECTED_NUMBERS.md)
and [`oad/RESULTS.md`](../oad/RESULTS.md).

| Folder | What it is | Why it is out of date |
|---|---|---|
| `datect/` | The forecast system | Describes the retired per-site models; the served model is one random forest at every beach. It calls the 2022–2023 holdout "fully unbiased", but [those years have been read many times](../docs/CORRECTED_NUMBERS.md#how-often-the-holdout-has-been-read). |
| `oad_mdpi/`, `oad_cvpr/` | The satellite anomaly score | The headline comparison is wrong: PCA's near-zero R² probably comes from a penalty applied to unscaled scores, and other masked models are also positive in every region. See [the known problems](../oad/RESULTS.md#known-problems-with-the-forecast-comparison-found-2026-11-24-not-re-run). |
