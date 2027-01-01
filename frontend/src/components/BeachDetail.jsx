import React, { Suspense, lazy, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { format, parseISO, subYears } from 'date-fns'
import Caution from './ui/Caution'
import { alertPlain, rangeShadesText, weakSiteText } from '../lib/copy'
import { formatDate } from '../lib/format'
import { levelKey, siteReliability } from '../lib/risk'
import { storeSite } from '../lib/storedSite'

// The charting code is large, and the table must not wait for it
const HistoryChart = lazy(() => import('./HistoryChart'))

/** The chosen beach: what its alert means, its past year, and its latest lab results. */
export default function BeachDetail({ row, live, reliability, config }) {
  const navigate = useNavigate()
  const { site, value, band, recentMeasurements } = row
  const forecast = useMemo(
    () => ({ date: live.target, anchorDate: live.issued, value, band, label: 'New forecast' }),
    [live.target, live.issued, value, band],
  )
  const since = format(subYears(parseISO(live.target), 1), 'yyyy-MM-dd')

  return (
    <>
      <div className="flex items-center justify-between gap-2 min-h-[1.75rem]">
        <h2>{site}</h2>
        {value != null && (
          <button type="button" className="btn" onClick={() => { storeSite(site); navigate('/past') }}>Open in Past weeks</button>
        )}
      </div>
      {value == null ? (
        <p className="mt-1 text-sm">
          {recentMeasurements.length
            ? `No forecast: the last public result is more than ${live.maxResultAgeDays} days old.`
            : 'No forecast: there are no public lab results for this beach.'}
        </p>
      ) : (
        <>
          <p className="mt-1 mb-2 text-sm">{alertPlain(levelKey(row.alert), config.spikeThreshold)}</p>
          {siteReliability(reliability) === 'weak' && (
            <Caution>{weakSiteText(site, reliability, config.windows.holdout.label)}</Caution>
          )}
          <div className="mt-2 min-h-[27rem] sm:min-h-[22rem]">
            <Suspense fallback={<p className="text-sm text-gray-500">Loading the chart</p>}>
              <HistoryChart site={site} config={config} since={since} forecast={forecast} />
            </Suspense>
          </div>
          <p className="mt-1 text-xs text-gray-500">
            {rangeShadesText(config.bandLevel)} Dots are lab results; hollow ones fell outside the outer band. The line is what was forecast a week before
            each one. Results too low to measure are drawn at 0.
          </p>
        </>
      )}
      {recentMeasurements.length > 0 && (
        <>
          <h2 className="mt-4 mb-1">Recent lab results</h2>
          <table className="data-table">
            <thead>
              <tr><th scope="col">Date</th><th scope="col">Species</th><th scope="col" className="num">µg/g</th></tr>
            </thead>
            <tbody>
              {recentMeasurements.slice(-5).reverse().map((m) => (
                <tr key={m.date}><td>{formatDate(m.date)}</td><td>{m.species}</td><td className="num">{m.printed}</td></tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </>
  )
}
