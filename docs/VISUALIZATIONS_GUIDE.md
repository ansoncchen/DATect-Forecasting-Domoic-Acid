# Visualizations Guide

Every chart the dashboard shows, where it is produced, and how to read it. Plotly figures for the Data explorer page are built in `backend/visualizations.py`; the forecast and track-record charts are built in the frontend (`frontend/src/pages/`).

Risk categories used by every chart: Low `[0, 5)`, Moderate `[5, 20)`, High `[20, 40)`, Extreme `>= 40` µg/g; a value on a boundary belongs to the higher category.

## Data explorer (`frontend/src/pages/DataExplorer.jsx`)

| Chart (button) | Endpoint | Scope |
|---|---|---|
| Waterfall plot (Toxin at every site) | `/api/visualizations/waterfall` | all sites |
| DA vs Pseudo-nitzschia (Toxin and algae over time) | `/api/visualizations/comparison/{site}` | one site |

The page shows a one-line description of each chart and draws the server's figure unchanged. Both read the weekly processed dataset, so their `da` and `pn` are the **gap-filled** weekly series, not raw measurements.

**DA vs Pseudo-nitzschia** (`generate_time_series_comparison`) — weekly DA (capped at 80 µg/g) and PN, each min-max scaled to 0–1 on one axis. Shows MODIS chlorophyll instead when a site has no PN data. Useful for seeing whether PN peaks lead DA peaks.

**Waterfall plot** (`generate_waterfall_plot`) — one line per site, stacked by latitude (north at top). Each baseline is DA = 0; height above it is proportional to DA. Grey reference bars mark 20, 50 and 100 µg/g. Shows how blooms line up along the coast in time.

## Forecast page (`frontend/src/pages/Forecast.jsx`)

One screen: pick a site and a forecast week, and the page shows that week's forecast. Thresholds, alert levels, category bins and the range level come from `GET /api/config`; the page computes no metric itself.

- **Forecast card** — the predicted DA and its range, from `POST /api/forecast/enhanced` (the `ensemble` regression forecast, with the conformal error band; see [`ERROR_BAND.md`](ERROR_BAND.md)). A forecast with no band shows its value and why there is no range; a failed one shows its error.
- **Spike risk card** — the hybrid spike alert level, mapped from the API's alert field, with the classifier's score to two decimals. The score is not a calibrated chance ([`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md)), so the card also says what weeks at that level were followed by. If the last measurement before the forecast was already at or above 20 µg/g, it says so instead of a level and shows no score. If the classifier is missing for a week, the card keeps the level the forecast sets and says the classifier is unavailable.
- **Latest measurement card** — the newest measurement before the forecast and its age; a stale or missing one is flagged.
- **Measurements and forecasts** — a chart of the site's measurements (`GET /api/sites/{site}/history`) with the forecast and its range at the chosen week and the 20 µg/g line. For a past week it stops at that week's anchor, and the "Show what happened" toggle adds the measurements that followed. Measurements outside the range are hollow. The line and range break across gaps of more than three weeks; a forecast with no neighbour on either side is a short bar with a small marker.
- **More detail** — closed by default: the category chances taken from the range, and the five inputs the model leaned on most this week (association, not cause). Accuracy figures are on the Track record page.
- **All sites** — the same week's forecast for every site from `GET /api/forecast/all`, north to south, under a heading that names the week its rows belong to; a row selects its site. A week that is not precomputed is computed on demand and the page says so while it waits.

## Track record page (`frontend/src/pages/TrackRecord.jsx`)

Built from `GET /api/track-record` for the chosen window (holdout 2022–2023, validation 2019–2021) and optionally one site. Every panel scores real measurements only, each forecast made a week ahead from data up to its anchor.

- **Summary** — N, R², log R², MAE, how often the range held, jumps caught and alarms followed by a jump, for all sites or the selected one, and how often the range held at jumps, which is far less often than overall. "too few" replaces a figure the API does not report for lack of rows.
- **Forecast against measurement** — for all sites, a predicted-versus-actual scatter with each point's range and the 20 µg/g lines; for one site, its measurements and week-ahead forecasts over time (`GET /api/sites/{site}/history`, cut to the window).
- **What each alert level meant** — weeks at Quiet, Watch and Warning, and how many a jump followed.
- **Against simpler models** — the ensemble beside naive persistence and the linear model on the same measurements.
- **By site** — one row per site for the window; a row selects the site. Per-site figures rest on few measurements at some sites; read them as indicative.

The filtered rows can be downloaded as CSV; Plotly charts can be saved as PNG from their toolbar. For current headline values see [`CORRECTED_NUMBERS.md`](CORRECTED_NUMBERS.md).

## Reading the charts

- Check the range and how often it held at the site before trusting a point forecast. Where a range cannot be built the page says "No range" and why; that does not mean the forecast is certain.
- The Data explorer's charts show gap-filled weekly data: a smooth decline between peaks is the fill, not a measurement.
- Per-site metrics rest on few holdout measurements at some sites; read them as indicative.
