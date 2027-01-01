import React, { useEffect, useMemo, useRef, useState } from 'react'
import Plot from '../utils/Plot'
import { PLOT_CONFIG } from '../utils/plotConfig'
import Caution from './ui/Caution'
import { getSiteHistory } from '../services/datect'
import { buildGroundTraces } from '../lib/groundTraces'

/**
 * One beach's lab results with the forecast each was given a week earlier, fetched on its own.
 * @param {{ site: string, config: import('../services/contract').Config, since: string, until?: string,
 *   forecast?: { date: string, anchorDate: string, value: number, band: object } | null, range?: string }} props
 *   `until` is exclusive; `forecast` adds the coming week's point
 */
export default function HistoryChart({ site, config, since, until, forecast = null, range = 'all' }) {
  const [history, setHistory] = useState(null) // { site, rows }
  const [error, setError] = useState(null)
  const latest = useRef(0)

  useEffect(() => {
    const id = ++latest.current
    setError(null)
    getSiteHistory(site, since)
      .then((r) => latest.current === id && setHistory({ site, rows: r }))
      .catch((e) => latest.current === id && (setHistory(null), setError(e?.message || String(e))))
  }, [site, since])

  const built = useMemo(() => {
    if (!history || history.site !== site) return null
    const rows = history.rows.filter((r) => r.date >= since && (!until || r.date < until))
    return buildGroundTraces(rows, forecast, config, { range })
  }, [history, site, since, until, forecast, config, range])

  if (error) return <Caution>{error}</Caution>
  return (
    <div className="h-[27rem] sm:h-[22rem] bg-white border border-gray-300">
      {built
        ? <Plot data={built.traces} layout={built.layout} config={{ ...PLOT_CONFIG, displayModeBar: false }} useResizeHandler style={{ width: '100%', height: '100%' }} />
        : <p className="p-2 text-sm text-gray-500">Loading the chart</p>}
    </div>
  )
}
