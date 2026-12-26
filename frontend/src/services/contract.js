// The one place API response shapes are known. Everything else in the dashboard
// consumes the view models typed below and never touches an API field name.
import { windowLabel } from '../lib/format'

/**
 * @typedef {{ name: string, start: string, end: string, label: string }} Window
 *
 * @typedef {{
 *   spikeThreshold: number, regressionAlert: number, classifierCutoff: number,
 *   levels: { name: string, cutoff: number | null }[],
 *   categories: { lo: number, hi: number, label: string }[],
 *   windows: { validation: Window, holdout: Window, recent: Window },
 *   bandLevel: number, newestMeasurement: string, latestWeek: string,
 *   sites: string[], dateRange: { min: string, max: string }
 * }} Config
 *
 * @typedef {{
 *   probability: number | null, byClassifier: boolean, byRegression: boolean, fired: boolean,
 *   level: 'Quiet' | 'Watch' | 'Warning' | null, reason: string | null
 * }} Alert
 *
 * @typedef {{
 *   site: string, date: string, anchorDate: string | null, error: string | null,
 *   value: number | null,
 *   band: { lo: number, hi: number } | null,
 *   bandReason: string | null,
 *   categoryChances: number[] | null, bandPExceed: number | null,
 *   alert: Alert | null,
 *   lastMeasurement: { date: string, value: number } | null,
 *   recentMeasurements: { date: string, value: number }[],
 *   drivers: { feature: string, importance: number }[]
 * }} Forecast
 *
 * @typedef {{
 *   date: string, anchorDate: string, actual: number | null, predicted: number | null,
 *   lo: number | null, hi: number | null, probability: number | null,
 *   fired: boolean, level: string | null
 * }} HistoryRow
 *
 * @typedef {{ value: number, ci: [number, number] | null }} Stat
 *
 * @typedef {{
 *   n: number, r2: Stat | null, logR2: Stat | null, mae: Stat | null,
 *   models: { ensemble: object, naive: object, linear: object } | null,
 *   band: { coverage: number | null, inside: number, nBanded: number, onsetsInside: number },
 *   onsets: { n: number, caught: number, quiet: number, quietAlarmed: number },
 *   alarms: { n: number, followed: number, falseNearMiss: number },
 *   levels: Object<string, { weeks: number, followed: number }>
 * }} Reliability
 *
 * @typedef {{
 *   n: number, r2: Stat | null, logR2: Stat | null, mae: Stat | null
 * }} Headline
 *
 * @typedef {{
 *   headline: { overall: Headline },
 *   reliability: Object<string, { overall: Reliability, perSite: Object<string, Reliability> }>
 * }} Summary
 *
 * @typedef {{
 *   window: Window, overall: Reliability, perSite: Object<string, Reliability>,
 *   rows: { date: string, site: string, actual: number | null, ensemble: number | null,
 *           naive: number | null, linear: number | null, lo: number | null, hi: number | null,
 *           probability: number | null, fired: boolean }[]
 * }} TrackRecord
 */

const orNull = (v) => (v === undefined ? null : v)

/**
 * The API sends r2 / mae as a number or as [value, lo, hi] (a one-element array has no interval).
 * @returns {Stat | null}
 */
export function toStat(raw) {
  if (raw === null || raw === undefined) return null
  if (Array.isArray(raw)) {
    const [value, lo, hi] = raw
    if (value === null || value === undefined) return null
    return { value, ci: lo === null || lo === undefined || hi === null || hi === undefined ? null : [lo, hi] }
  }
  return { value: raw, ci: null }
}

function toWindow(name, start, end) {
  return { name, start, end, label: windowLabel(start, end) }
}

/** @returns {Config} */
export function toConfig(raw, rawSites) {
  const w = raw.eval_windows
  const bins = raw.category_bins
  return {
    spikeThreshold: raw.spike_threshold,
    regressionAlert: raw.regression_alert_threshold,
    classifierCutoff: raw.classifier_alert_cutoff,
    levels: raw.alert_levels.map((l) => ({ name: l.name, cutoff: l.cutoff })),
    categories: raw.category_labels.map((label, i) => ({
      lo: bins[i],
      hi: bins[i + 1] === null ? Infinity : bins[i + 1],
      label: label.split(' (')[0],
    })),
    windows: {
      validation: toWindow('validation', w.validation_start, w.validation_end),
      holdout: toWindow('holdout', w.holdout_start, w.holdout_end),
      recent: toWindow('recent', w.recent_start, w.recent_end),
    },
    bandLevel: raw.band_level,
    newestMeasurement: raw.newest_measurement_date,
    latestWeek: raw.latest_forecast_week,
    sites: raw.sites_north_to_south,
    dateRange: { min: rawSites.date_range.min, max: rawSites.date_range.max },
  }
}

/** @returns {Alert | null} */
function toAlert(raw) {
  if (!raw) return null
  return {
    probability: orNull(raw.classifier_probability),
    byClassifier: raw.by_classifier,
    byRegression: raw.by_regression,
    fired: raw.alert,
    level: orNull(raw.level),
    reason: orNull(raw.level_reason),
  }
}

function toBand(raw) {
  return raw ? { lo: raw.lo, hi: raw.hi } : null
}

function toDrivers(regression) {
  const importance = regression?.feature_importance
  if (!importance) return []
  return Object.entries(importance)
    .map(([feature, value]) => ({ feature, importance: value }))
    .sort((a, b) => b.importance - a.importance)
}

/** @returns {Forecast} */
export function toForecast(raw) {
  const error = raw.error ?? (raw.success === false ? 'The forecast failed' : null)
  const regression = raw.regression
  return {
    site: raw.site,
    date: raw.forecast_date,
    anchorDate: orNull(raw.anchor_date),
    error,
    value: error ? null : (regression?.predicted_da ?? null),
    band: toBand(raw.band),
    bandReason: orNull(raw.band_reason),
    categoryChances: raw.category_probabilities ?? raw.band?.category_probabilities ?? null,
    bandPExceed: raw.band_p_exceed ?? raw.band?.p_exceed ?? null,
    alert: toAlert(raw.alert),
    lastMeasurement: raw.last_measurement ?? null,
    recentMeasurements: raw.recent_measurements ?? [],
    drivers: toDrivers(regression),
  }
}

/** One Forecast per site; fields the endpoint does not carry are null or []. @returns {Forecast[]} */
export function toAllSites(raw) {
  return raw.sites.map((s) => ({
    site: s.site,
    date: raw.date,
    anchorDate: orNull(s.anchor_date),
    error: s.error ?? null,
    value: s.error ? null : orNull(s.predicted_da),
    band: toBand(s.band),
    bandReason: null,
    categoryChances: s.band?.category_probabilities ?? null,
    bandPExceed: s.band?.p_exceed ?? null,
    alert: toAlert(s.alert),
    lastMeasurement: s.last_measurement ?? null,
    recentMeasurements: [],
    drivers: [],
  }))
}

/** @returns {HistoryRow[]} */
export function toHistory(raw) {
  return raw.rows.map((r) => ({
    date: r.date,
    anchorDate: r.anchor_date,
    actual: orNull(r.actual_da),
    predicted: orNull(r.predicted_da),
    lo: orNull(r.band_lo),
    hi: orNull(r.band_hi),
    probability: orNull(r.spike_probability),
    fired: r.alert ?? r.spike_alert ?? false,
    level: orNull(r.level),
  }))
}

/**
 * The daily update. `sites` are Forecasts (error null and value null: no recent result), whose
 * measurements also carry `printed`, the result as the state printed it ("<5.5" is a non-detect).
 */
export function toLive(raw) {
  const { score } = raw
  return {
    issued: raw.issued,
    target: raw.target,
    maxResultAgeDays: raw.max_result_age_days,
    sites: raw.sites.map(({ site, results, forecast }) => ({
      site,
      value: forecast?.value ?? null,
      band: forecast?.band ?? null,
      alert: forecast && {
        level: forecast.level,
        reason: forecast.level ? null : 'already_at_or_above_threshold',
      },
      recentMeasurements: results,
      lastMeasurement: results.at(-1) ?? null,
    })),
    score: {
      n: score.n,
      since: score.since,
      mae: orNull(score.mae),
      maeLastValue: orNull(score.mae_last_value),
      rises: score.rises ?? 0,
      risesCaught: score.rises_caught ?? 0,
      alarms: score.alarms ?? 0,
      alarmsFollowed: score.alarms_followed ?? 0,
    },
  }
}

const toModelScores = (m) => (m ? { r2: m.r2, mae: m.mae } : null)

/** @returns {Reliability} */
function toReliability(raw) {
  const m = raw.models
  return {
    n: raw.n,
    r2: toStat(raw.r2),
    logR2: toStat(raw.log_r2),
    mae: toStat(raw.mae),
    models: m ? { ensemble: toModelScores(m.ensemble), naive: toModelScores(m.naive), linear: toModelScores(m.linear) } : null,
    band: {
      coverage: orNull(raw.band.coverage),
      inside: raw.band.inside,
      nBanded: raw.band.n_banded,
      onsetsInside: raw.band.onsets_inside,
    },
    onsets: {
      n: raw.onsets.n,
      caught: raw.onsets.caught,
      quiet: raw.onsets.quiet,
      quietAlarmed: raw.onsets.quiet_alarmed,
    },
    alarms: {
      n: raw.alarms.n,
      followed: raw.alarms.followed_by_jump,
      falseNearMiss: raw.alarms.false_near_miss,
    },
    levels: Object.fromEntries(
      Object.entries(raw.levels).map(([name, l]) => [name, { weeks: l.weeks, followed: l.followed_by_jump }]),
    ),
  }
}

const mapValues = (obj, fn) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, fn(v)]))

/** @returns {Headline} */
function toHeadline(raw) {
  return {
    n: raw.n,
    r2: toStat(raw.r2),
    logR2: toStat(raw.r2_log1p),
    mae: toStat(raw.mae),
  }
}

/** @returns {Summary} */
export function toSummary(raw) {
  return {
    headline: { overall: toHeadline(raw.overall) },
    reliability: mapValues(raw.reliability, (r) => ({
      overall: toReliability(r.summary),
      perSite: mapValues(r.per_site, toReliability),
    })),
  }
}

/** @returns {TrackRecord} */
export function toTrackRecord(raw) {
  const w = raw.window
  return {
    window: toWindow(w.name, w.start, w.end),
    overall: toReliability(raw.summary),
    perSite: mapValues(raw.per_site, toReliability),
    rows: raw.rows.map((r) => ({
      date: r.date,
      site: r.site,
      actual: orNull(r.actual_da),
      ensemble: orNull(r.predicted_da),
      naive: orNull(r.naive_prediction),
      linear: orNull(r.predicted_da_linear),
      lo: orNull(r.band_lo),
      hi: orNull(r.band_hi),
      probability: orNull(r.spike_probability),
      fired: r.alert ?? r.spike_alert ?? false,
    })),
  }
}
