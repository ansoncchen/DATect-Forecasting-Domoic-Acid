import React, { useEffect, useMemo, useRef, useState } from 'react'
import { useConfig } from '../context/ConfigContext'
import { getLive, getTrackRecord } from '../services/datect'
import { exportCsv } from '../lib/csv'
import { jumpDefinition, rangeAtRisesText, rangeShadesText } from '../lib/copy'
import { formatPct, formatStat, formatValue } from '../lib/format'
import Panel from '../components/ui/Panel'
import More from '../components/ui/More'
import Caution from '../components/ui/Caution'
import LiveScore from '../components/LiveScore'
import HistoryChart from '../components/HistoryChart'
import AlertLevelTable from '../components/trackrecord/AlertLevelTable'
import WindowSelector from '../components/trackrecord/WindowSelector'
import PerSiteTable, { RangeHeld } from '../components/trackrecord/PerSiteTable'
import PredictedVsActualChart from '../components/trackrecord/PredictedVsActualChart'
import ModelComparison from '../components/trackrecord/ModelComparison'

const muted = 'text-gray-500'

function Item({ label, children }) {
  return (
    <div>
      <dt className="text-xs text-gray-500">{label}</dt>
      <dd className="tabular-nums">{children}</dd>
    </div>
  )
}

function BigStat({ label, value, note }) {
  return (
    <div>
      <dt className="text-sm text-gray-700">{label}</dt>
      <dd className="mt-0.5 text-xl font-bold tabular-nums">{value}</dd>
      {note && <dd className="text-xs text-gray-500 mt-0.5">{note}</dd>}
    </div>
  )
}

export default function TrackRecord() {
  const { config } = useConfig()
  const [windowName, setWindowName] = useState('holdout')
  const [site, setSite] = useState('')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [live, setLive] = useState(null)
  const latest = useRef(0)

  useEffect(() => {
    let shown = true
    getLive()
      .then((l) => shown && setLive(l))
      .catch(() => {}) // the test-years record stands without it
    return () => {
      shown = false
    }
  }, [])

  useEffect(() => {
    const id = ++latest.current
    setLoading(true)
    setError(null)
    getTrackRecord(windowName)
      .then((r) => latest.current === id && (setData(r), setLoading(false)))
      .catch((e) => latest.current === id && (setData(null), setError(e?.message || String(e)), setLoading(false)))
    return () => {
      latest.current++
    }
  }, [windowName])

  const shownName = data?.window.name
  const label = data?.window.label
  const scope = data ? (site ? data.perSite[site] : data.overall) : null
  const rows = useMemo(() => (data ? data.rows.filter((r) => !site || r.site === site) : []), [data, site])

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold text-gray-900">Track record</h1>
        <p className="text-sm text-gray-700 mt-1 max-w-3xl">
          How good were past forecasts? Each lab measurement here was forecast one week ahead, using only data
          available at the time, and then compared with what the lab found.
        </p>
      </div>
      {live && <LiveScore score={live.score} config={config} />}
      <WindowSelector config={config} windowName={windowName} site={site} onWindow={setWindowName} onSite={setSite} />
      {error && <Caution>{error}</Caution>}
      {loading && !data && !error && <p className="text-sm text-gray-500">Loading</p>}
      {data && (
        <div className={`space-y-4 ${loading ? 'opacity-60' : ''}`}>
          <Panel className="p-3">
            <h2>{site || 'All sites'}, {label}</h2>
            <p className="text-xs text-gray-500 mt-0.5">
              {scope ? `${scope.n} lab measurements. ` : ''}
              {{
                recent: `${label} was added after the model was chosen; only autumn 2026 had been looked at before.`,
                holdout: `${label} was held out when the model was chosen, and has been checked many times since.`,
                validation: `${label} was used to tune the model, so these numbers flatter it.`,
              }[shownName]}
            </p>
            {scope ? (
              <>
                <dl className="mt-4 grid grid-cols-2 lg:grid-cols-4 gap-x-6 gap-y-4">
                  <BigStat
                    label="Typical error"
                    value={scope.mae ? `${formatValue(scope.mae.value)} µg/g` : 'too few'}
                    note="how far off a forecast was, on average"
                  />
                  <BigStat
                    label="Inside the likely range"
                    value={scope.band.nBanded ? formatPct(scope.band.coverage) : 'too few'}
                    note={scope.band.nBanded ? `${scope.band.inside} of ${scope.band.nBanded} measurements (target ${formatPct(config.bandLevel)})` : null}
                  />
                  <BigStat
                    label="Sudden rises caught"
                    value={scope.onsets.n ? `${scope.onsets.caught} of ${scope.onsets.n}` : 'no rises'}
                    note={scope.onsets.n ? `the alert was raised a week before a rise to ${config.spikeThreshold}+` : null}
                  />
                  <BigStat
                    label="Alarms followed by a rise"
                    value={`${scope.alarms.followed} of ${scope.alarms.n}`}
                    note={scope.alarms.n > scope.alarms.followed ? `${scope.alarms.falseNearMiss} of the false alarms came close (10–20 µg/g)` : null}
                  />
                </dl>
                {data.overall.onsets.n > 0 && (
                  <p className="mt-4 text-sm text-gray-700 max-w-3xl">{rangeAtRisesText(data.overall)}</p>
                )}
                <p className="mt-2 text-xs text-gray-500">{jumpDefinition(config.spikeThreshold)}</p>
                <More summary="Show statistics" className="mt-3">
                  <dl className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-x-6 gap-y-3 text-sm">
                    <Item label="N">{scope.n}</Item>
                    <Item label="R²">{scope.r2 ? formatStat(scope.r2, 2) : <span className={muted}>too few</span>}</Item>
                    <Item label="Log R²">{scope.logR2 ? formatStat(scope.logR2, 2) : <span className={muted}>too few</span>}</Item>
                    <Item label="MAE (µg/g)">{scope.mae ? formatStat(scope.mae, 1) : <span className={muted}>too few</span>}</Item>
                    <Item label={`Range held (${formatPct(config.bandLevel)})`}><RangeHeld reliability={scope} /></Item>
                  </dl>
                  <p className="mt-2 text-xs text-gray-500">
                    Brackets are 95% bootstrap intervals. R² is the share of the ups and downs the forecast explains (1 is
                    perfect); log R² is the same on a log scale, so low values count as much as spikes.
                  </p>
                </More>
              </>
            ) : (
              <p className="mt-2 text-sm text-gray-500">No measurements at this site in this window.</p>
            )}
          </Panel>

          {scope && (
            <>
              <Panel className="p-3">
                {site ? (
                  <>
                    <h2>Measurements and forecasts, {site}</h2>
                    <p className="text-sm text-gray-600 max-w-3xl mt-0.5 mb-2">
                      Dots are lab measurements. The blue line is what the model forecast a week before each one, with its
                      likely range shaded; hollow dots fell outside the outer band. {rangeShadesText(config.bandLevel)}
                    </p>
                    <HistoryChart site={site} config={config} since={data.window.start} until={data.window.end} />
                  </>
                ) : (
                  <>
                    <h2>Forecast against measurement, all sites</h2>
                    <p className="text-sm text-gray-600 max-w-3xl mt-0.5">
                      Each point is one measurement. A point on the gray line was forecast exactly; points above it were
                      over-forecast, points below it under-forecast. The dashed lines mark {config.spikeThreshold} µg/g.
                    </p>
                    <div className="mt-2 border border-gray-300"><PredictedVsActualChart rows={rows} config={config} /></div>
                  </>
                )}
              </Panel>

              <Panel className="p-3">
                <h2>What each alert level meant, {site || 'all sites'}</h2>
                <p className="text-sm text-gray-600 mt-0.5 max-w-3xl">
                  How many weeks at each level were followed by a sudden rise. Weeks already at or above{' '}
                  {config.spikeThreshold} µg/g are left out, because the alert does not apply to them.
                  {site && ' One site has few rises, so read these as counts, not rates.'}
                </p>
                <AlertLevelTable reliability={scope} config={config} />
              </Panel>

              <Panel className="p-3">
                <h2>Compared with simpler methods, {site || 'all sites'}</h2>
                <p className="text-sm text-gray-600 mt-0.5 max-w-3xl">
                  The simplest forecast is to repeat the last measurement. A useful model should beat it on the same
                  measurements.
                </p>
                <ModelComparison models={scope.r2 ? scope.models : null} />
              </Panel>
            </>
          )}

          <PerSiteTable config={config} perSite={data.perSite} site={site} label={label} onSelectSite={setSite} />

          <div>
            <button
              type="button"
              disabled={rows.length === 0}
              onClick={() => exportCsv(rows, `datect_track_record_${shownName}_${site ? site.replace(/\s+/g, '_') : 'all'}.csv`)}
              className="btn"
            >
              Download CSV
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
