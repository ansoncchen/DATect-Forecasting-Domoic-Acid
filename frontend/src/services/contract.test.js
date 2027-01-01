import { describe, it, expect } from 'vitest'
import {
  toForecast, toConfig, toSummary, toStat, toAllSites, toHistory, toTrackRecord, toLive,
} from './contract'
import configFixture from './__fixtures__/config.json'
import sitesFixture from './__fixtures__/sites.json'
import forecastFixture from './__fixtures__/forecast.json'
import forecastNoBandFixture from './__fixtures__/forecast_noband.json'
import forecastFailedFixture from './__fixtures__/forecast_failed.json'
import summaryFixture from './__fixtures__/summary.json'
import allSitesFixture from './__fixtures__/all_sites.json'
import historyFixture from './__fixtures__/history.json'
import trackRecordFixture from './__fixtures__/track_record.json'

describe('contract adapters', () => {
  it('maps a forecast with its band and alert parts', () => {
    const f = toForecast(forecastFixture)
    expect(f.site).toBe('Newport')
    expect(f.value).toBeCloseTo(forecastFixture.regression.predicted_da)
    expect(f.error).toBeNull()
    expect(f.band.lo).toBeLessThan(f.value)
    expect(f.band.hi).toBeGreaterThan(f.value)
    expect(f.categoryChances.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6)
    expect(typeof f.alert.byClassifier).toBe('boolean')
    expect(['Quiet', 'Watch', 'Warning', null]).toContain(f.alert.level)
    expect(f.lastMeasurement.date <= f.anchorDate).toBe(true)
    expect(f.recentMeasurements.length).toBeLessThanOrEqual(6)
    expect(f.recentMeasurements.at(-1)).toEqual(f.lastMeasurement)
  })

  it('maps drivers, most important first', () => {
    const f = toForecast(forecastFixture)
    expect(f.drivers[0].importance).toBeGreaterThanOrEqual(f.drivers[1].importance)
    expect(f.bandPExceed).toBe(0.016)
  })

  it('leaves band fields null when the API sends no band', () => {
    const f = toForecast(forecastNoBandFixture)
    expect(f.band).toBeNull(); expect(f.categoryChances).toBeNull(); expect(f.bandPExceed).toBeNull()
    expect(f.bandReason).toBe('fewer than 30 earlier forecast errors')
    expect(f.alert.level).toBeNull()
    expect(f.alert.reason).toBe('already_at_or_above_threshold')
  })

  it('keeps measurements on a failed forecast', () => {
    const f = toForecast(forecastFailedFixture)
    expect(f.error).toBeTruthy(); expect(f.value).toBeNull(); expect(f.alert).toBeNull(); expect(f.band).toBeNull()
    expect(f.drivers).toEqual([])
    expect(f.anchorDate).toBe('2002-12-30')
    expect(f.lastMeasurement).toBeTruthy(); expect(f.recentMeasurements).toHaveLength(6)
  })

  it('maps the API\'s bare failure, which has no anchor or measurements, to nulls', () => {
    const f = toForecast({ success: false, forecast_date: '2023-12-25', site: 'Newport', error: 'boom' })
    expect(f.anchorDate).toBeNull()
    expect(f.error).toBe('boom')
    expect(f.value).toBeNull(); expect(f.band).toBeNull(); expect(f.alert).toBeNull()
    expect(f.lastMeasurement).toBeNull(); expect(f.recentMeasurements).toEqual([])
  })

  it('keeps a missing classifier as null beside the regression-driven level', () => {
    const noClassifier = {
      ...forecastFixture,
      alert: { classifier_probability: null, by_classifier: false, by_regression: true, alert: true, level: 'Watch', level_reason: 'no_classifier' },
    }
    const f = toForecast(noClassifier)
    expect(f.alert).toMatchObject({ probability: null, level: 'Watch', reason: 'no_classifier', byRegression: true })
    expect(toForecast({ ...noClassifier, alert: { level: 'Quiet' } }).alert.probability).toBeNull()
  })

  it('builds config thresholds, levels, categories and site order', () => {
    const c = toConfig(configFixture, sitesFixture)
    expect(c.spikeThreshold).toBe(20); expect(c.regressionAlert).toBe(12); expect(c.classifierCutoff).toBe(0.1)
    expect(c.levels.find(l => l.name === 'Warning')).toEqual({ name: 'Warning', cutoff: 0.35 })
    expect(c.windows.holdout.label).toBe('2022–2023'); expect(c.windows.validation.label).toBe('2019–2021')
    expect(c.windows.recent).toEqual({ name: 'recent', start: '2024-01-01', end: '2026-11-30', label: '2024–2026' })
    expect(c.latestWeek).toBe('2026-11-23')
    expect(c.categories.map(k => k.lo)).toEqual([0, 5, 20, 40]); expect(c.categories.at(-1).hi).toBe(Infinity)
    expect(c.categories.map(k => k.label)).toEqual(['Low', 'Moderate', 'High', 'Extreme'])
    expect(c.sites[0]).toBe('Kalaloch'); expect(c.sites.at(-1)).toBe('Gold Beach')
    expect(c.dateRange).toEqual({ min: '2003-01-06', max: '2026-11-23' })
    expect(c.bandLevel).toBe(0.8)
  })

  it('maps the holdout reliability summary', () => {
    const r = toSummary(summaryFixture).reliability.holdout
    expect(r.overall.onsets).toEqual({ n: 27, caught: 20, quiet: 303, quietAlarmed: 116 })
    expect(r.overall.alarms).toEqual({ n: 136, followed: 20, falseNearMiss: 53 })
    expect(r.overall.levels.Watch).toEqual({ weeks: 71, followed: 7 })
    expect(r.overall.levels.Warning).toEqual({ weeks: 65, followed: 13 })
    expect(r.overall.band.onsetsInside).toBe(summaryFixture.reliability.holdout.summary.band.onsets_inside)
    expect(r.perSite.Newport.band).toMatchObject({ inside: 24, nBanded: 49 })
    expect(r.perSite.Newport.onsets).toEqual({ n: 6, caught: 5, quiet: 25, quietAlarmed: 13 })
    expect(r.perSite['Cannon Beach'].n).toBe(2); expect(r.perSite['Cannon Beach'].r2).toBeNull()
  })

  it('normalizes r2 sent as a number or as [v, lo, hi]', () => {
    expect(toStat(0.516)).toEqual({ value: 0.516, ci: null })
    expect(toStat([0.516, 0.308, 0.654])).toEqual({ value: 0.516, ci: [0.308, 0.654] })
    expect(toStat([0.516])).toEqual({ value: 0.516, ci: null })
    expect(toStat(null)).toBeNull()
  })

  it('maps all-sites rows with the fields the endpoint lacks as null', () => {
    const rows = toAllSites(allSitesFixture)
    expect(rows).toHaveLength(10)
    expect(rows[0]).toMatchObject({ site: 'Kalaloch', date: '2023-12-25', error: null, categoryChances: expect.any(Array) })
    expect(rows[0].recentMeasurements).toEqual([])
    expect(rows[0].drivers).toEqual([])
  })

  it('maps an all-sites row with no anchor to null', () => {
    const [row] = toAllSites({ date: '2023-12-25', sites: [{ site: 'Newport', error: 'boom' }] })
    expect(row.anchorDate).toBeNull()
  })

  it('maps history rows', () => {
    const rows = toHistory(historyFixture)
    expect(rows[0]).toEqual({
      date: '2019-01-09', actual: 0, predicted: 1.4643881592840915, lo: 0.30772237334590713, hi: 5.368568848627103,
      innerLo: 0.8356460134230488, innerHi: 2.7285765391463763, probability: 0.015960747376084328, level: 'Quiet',
    })
  })

  it('maps the track record', () => {
    const t = toTrackRecord(trackRecordFixture)
    expect(t.window).toMatchObject({ name: 'holdout', start: '2022-01-01', label: '2022–2023' })
    expect(t.overall.n).toBe(420)
    expect(t.overall.models.naive.r2).toBeCloseTo(0.227, 3)
    expect(t.perSite['Cannon Beach'].r2).toBeNull()
    expect(t.rows).toHaveLength(trackRecordFixture.rows.length)
    expect(t.rows[0]).toEqual({
      date: '2022-01-03', site: 'Long Beach', actual: 1, ensemble: 1.8471822634776618, naive: 1,
      linear: 2.677629114456127, lo: 0.27409263389393757, hi: 7.650035855763593, probability: 0.0376371406018734, fired: false,
    })
  })
})

describe('toLive', () => {
  const raw = {
    issued: '2030-01-10', target: '2030-01-17', max_result_age_days: 45, score: { n: 0, since: '2030-01-10' },
    sites: [
      { site: 'Quinault', results: [], forecast: null },
      { site: 'Newport', results: [{ date: '2030-01-05', value: 5.5, printed: '<5.5', species: 'Mussels' }],
        forecast: { value: 2, band: null, score: 0.05, alert: false, level: 'Quiet' } },
      { site: 'Copalis', results: [{ date: '2030-01-05', value: 30, printed: '30', species: 'Razor Clams' }],
        forecast: { value: 25, band: { lo: 9, hi: 60 }, score: 0.9, alert: true, level: null } },
    ],
  }
  it('keeps the model\'s error apart from the last value\'s', () => {
    const score = {
      n: 12, since: '2030-01-10', mae: 9, mae_last_value: 7.5, rises: 3, rises_caught: 2, alarms: 5, alarms_followed: 1,
    }
    expect(toLive({ ...raw, score }).score).toEqual({
      n: 12, since: '2030-01-10', mae: 9, maeLastValue: 7.5, rises: 3, risesCaught: 2, alarms: 5, alarmsFollowed: 1,
    })
  })
  it('keeps a beach without a recent result empty, and never calls a high beach quiet', () => {
    const [quinault, newport, copalis] = toLive(raw).sites
    expect([quinault.value, quinault.alert, quinault.lastMeasurement]).toEqual([null, null, null])
    expect(newport.lastMeasurement.printed).toBe('<5.5')
    expect(newport.alert).toEqual({ level: 'Quiet', reason: null })
    expect(copalis.alert.reason).toBe('already_at_or_above_threshold')
  })
})
