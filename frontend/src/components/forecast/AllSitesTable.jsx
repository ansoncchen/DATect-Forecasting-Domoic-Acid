import React, { useEffect, useRef, useState } from 'react'
import Panel from '../ui/Panel'
import Caution from '../ui/Caution'
import LevelTag from '../ui/LevelTag'
import SiteTable from '../ui/SiteTable'
import { getAllSites } from '../../services/datect'
import { daysBetween, formatAge, formatDate, formatValue } from '../../lib/format'
import { STALE_DAYS, isStale, levelKey, siteReliability } from '../../lib/risk'

const muted = 'text-gray-500'

function LastCell({ forecast }) {
  const last = forecast?.lastMeasurement
  if (!last) return <span className={muted}>none</span>
  if (!forecast.anchorDate) return formatValue(last.value)
  const age = daysBetween(last.date, forecast.anchorDate)
  return (
    <>
      {formatValue(last.value)}{' '}
      <span className={muted}>
        ({formatAge(age)} before){isStale(last.date, forecast.anchorDate) ? ' *' : ''}
      </span>
    </>
  )
}

function ForecastCells({ forecast, config }) {
  if (!forecast) return <td colSpan={2} className={muted}>No forecast</td>
  if (forecast.error) return <td colSpan={2} className={muted}>{forecast.error}</td>
  const { band } = forecast
  return (
    <>
      <td className="whitespace-nowrap">
        {forecast.value == null ? '—' : formatValue(forecast.value)}{' '}
        {band && <span className={muted}>(likely {formatValue(band.lo)}–{formatValue(band.hi)})</span>}
      </td>
      <td className="whitespace-nowrap">
        <LevelTag level={levelKey(forecast.alert)} config={config} />
      </td>
    </>
  )
}

/**
 * Every site north to south for one week; selecting a row switches the page's site.
 * Fetches on its own, once `ready`, so it never competes with the page's forecast.
 * @param {{ week: string, site: string, ready: boolean, config: import('../../services/contract').Config,
 *   summary: import('../../services/contract').Summary | null, onSelectSite: (s: string) => void }} props
 */
export default function AllSitesTable({ week, site, ready, config, summary, onSelectSite }) {
  const [shown, setShown] = useState(null) // { week, rows }
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const latest = useRef(0)

  useEffect(() => {
    if (!ready) return undefined
    const id = ++latest.current
    setLoading(true)
    setError(null)
    getAllSites(week)
      .then((r) => latest.current === id && (setShown({ week, rows: r }), setLoading(false)))
      .catch((e) => latest.current === id && (setShown(null), setError(e?.message || String(e)), setLoading(false)))
    return () => {
      latest.current++
    }
  }, [week, ready])

  const bySite = new Map((shown?.rows ?? []).map((f) => [f.site, f]))
  const holdout = summary?.reliability?.holdout

  return (
    <Panel className="p-3">
      <h2>All sites{shown && `, week of ${formatDate(shown.week)}`}</h2>
      <p className="text-xs text-gray-500 mt-0.5">North to south. Click a site to see its forecast above.</p>
      {(loading || (!ready && !shown)) && (
        <p className="text-xs text-gray-500 mt-2">
          Loading all sites for the week of {formatDate(week)}; this can take a minute when forecasts are not precomputed
        </p>
      )}
      {error && <Caution>Could not load all sites: {error}</Caution>}
      {shown && (
        <div className={`mt-2 ${loading ? 'opacity-60' : ''}`}>
          <SiteTable
            sites={config.sites}
            selected={site}
            onSelect={onSelectSite}
            heads={[['Last measured (µg/g)'], ['Forecast (µg/g)'], ['Rise alert']]}
            cells={(name) => (
              <>
                <td className="whitespace-nowrap"><LastCell forecast={bySite.get(name)} /></td>
                <ForecastCells forecast={bySite.get(name)} config={config} />
              </>
            )}
            tag={(name) => holdout && siteReliability(holdout.perSite[name]) === 'weak' && (
              <span className={`ml-1.5 text-xs ${muted}`}>less reliable</span>
            )}
          />
        </div>
      )}
      {shown && (
        <p className="text-xs text-gray-500 mt-2">
          * The last sample was more than {STALE_DAYS / 7} weeks before the forecast, so treat that forecast with caution.
        </p>
      )}
    </Panel>
  )
}
