import React from 'react'
import Panel from '../ui/Panel'
import More from '../ui/More'
import { formatPct } from '../../lib/format'
import { bandVsAlertText } from '../../lib/copy'
import { siteReliability } from '../../lib/risk'
import { featureLabel } from '../../lib/featureNames'

const GRAY_RAMP = ['var(--gray-100)', 'var(--gray-300)', 'var(--gray-400)', 'var(--gray-700)']
const TOP_DRIVERS = 5

function Tile({ title, foot, children }) {
  return (
    <div className="border border-gray-300 p-3">
      <div className="text-xs text-gray-500">{title}</div>
      <div className="mt-1">{children}</div>
      {foot && <div className="mt-2 text-[11px] leading-snug text-gray-500">{foot}</div>}
    </div>
  )
}

function CategoryChances({ forecast, summary, config }) {
  const { site, band, alert, categoryChances } = forecast
  const ready = band && alert && categoryChances
  const weak = summary && siteReliability(summary.reliability.holdout.perSite[site]) === 'weak'
  return (
    <Tile
      title="Category chances (from the range)"
      foot={
        ready && (
          <>
            {bandVsAlertText(forecast, config.spikeThreshold)}
            {weak && ' The range is less reliable here (see Track record).'}
          </>
        )
      }
    >
      {ready ? (
        <>
          <div className="flex h-2.5 gap-0.5">
            {categoryChances.map((p, i) => (
              <div key={config.categories[i].label} style={{ flex: `${p} 1 0`, background: GRAY_RAMP[i] }} />
            ))}
          </div>
          <div className="grid grid-cols-2 gap-x-3 mt-2 text-xs tabular-nums">
            {categoryChances.map((p, i) => (
              <span key={config.categories[i].label}>
                {config.categories[i].label} {formatPct(p)}
              </span>
            ))}
          </div>
          <p className="mt-2 text-[11px] leading-snug text-gray-500">
            Share of past forecast errors that would put the week in each category.
          </p>
        </>
      ) : (
        <span className="text-sm text-gray-500">No range for this forecast</span>
      )}
    </Tile>
  )
}

function Drivers({ forecast }) {
  const top = forecast.drivers.slice(0, TOP_DRIVERS)
  return (
    <Tile title="What the model leaned on" foot={top.length > 0 && 'Importance is association, not cause.'}>
      {top.length > 0 ? (
        <ol className="text-xs space-y-0.5 list-decimal list-inside text-gray-700">
          {top.map((d) => (
            <li key={d.feature}>{featureLabel(d.feature)}</li>
          ))}
        </ol>
      ) : (
        <span className="text-sm text-gray-500">
          {forecast.error ? 'No forecast for this week' : 'Not available for this forecast'}
        </span>
      )}
    </Tile>
  )
}

/**
 * What stands behind the chosen week's forecast, one click away. Accuracy is on the Track record page.
 * @param {{ forecast: import('../../services/contract').Forecast,
 *   summary: import('../../services/contract').Summary | null,
 *   config: import('../../services/contract').Config, loading: boolean }} props
 */
export default function MoreDetail({ forecast, summary, config, loading }) {
  return (
    <Panel className={`p-3 ${loading ? 'opacity-60' : ''}`}>
      <More summary={`More detail for ${forecast.site}`} summaryClassName="text-base font-bold text-gray-900">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <CategoryChances forecast={forecast} summary={summary} config={config} />
          <Drivers forecast={forecast} />
        </div>
      </More>
    </Panel>
  )
}
