import React, { useState } from 'react'
import Panel from '../ui/Panel'
import SiteTable from '../ui/SiteTable'
import { formatPct, formatStat } from '../../lib/format'
import { siteReliability } from '../../lib/risk'

const muted = 'text-gray-500'
const HEADS = [['Measurements', 'num'], ['Typical error (µg/g)', 'num'], ['Inside likely range', 'num'], ['Sudden rises caught', 'num']]
const MORE_HEADS = [['Alarms followed by a rise', 'num'], ['R²', 'num'], ['Log R²', 'num']]

/** The share of measurements inside the range, as 'inside of banded (pct)'; 'too few' when the API's sample is small. */
export function RangeHeld({ reliability }) {
  if (siteReliability(reliability) === 'too-few') return <span className={muted}>too few</span>
  const { inside, nBanded, coverage } = reliability.band
  return <>{inside} of {nBanded} ({formatPct(coverage)})</>
}

function Stat({ stat, digits }) {
  return stat ? <>{formatStat(stat, digits)}</> : <span className={muted}>too few</span>
}

/**
 * One row per site. The plain columns show by default; R², log R² and intervals are one click away.
 * @param {{ config: import('../../services/contract').Config,
 *   perSite: Object<string, import('../../services/contract').Reliability>,
 *   site: string, label: string, onSelectSite: (s: string) => void }} props
 */
export default function PerSiteTable({ config, perSite, site, label, onSelectSite }) {
  const [full, setFull] = useState(false)
  return (
    <Panel className="p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2>By site, {label}</h2>
          <p className="text-xs text-gray-500 mt-0.5">North to south. Click a site to see only its results.</p>
        </div>
        <label className="inline-flex items-center gap-1.5 text-xs text-gray-700 cursor-pointer">
          <input type="checkbox" checked={full} onChange={(e) => setFull(e.target.checked)} />
          Show all statistics
        </label>
      </div>
      <div className="mt-2">
        <SiteTable
          sites={config.sites}
          selected={site}
          onSelect={onSelectSite}
          heads={full ? [...HEADS, ...MORE_HEADS] : HEADS}
          cells={(name) => {
            const r = perSite[name]
            if (!r) return <td colSpan={full ? 7 : 4} className={muted}>No measurements in this window</td>
            return (
              <>
                <td className="num">{r.n}</td>
                <td className="num">
                  {full ? <Stat stat={r.mae} digits={1} /> : r.mae ? r.mae.value.toFixed(1) : <span className={muted}>too few</span>}
                </td>
                <td className="num"><RangeHeld reliability={r} /></td>
                <td className="num">{r.onsets.n ? `${r.onsets.caught} of ${r.onsets.n}` : <span className={muted}>no rises</span>}</td>
                {full && (
                  <>
                    <td className="num">{r.alarms.followed} of {r.alarms.n}</td>
                    <td className="num"><Stat stat={r.r2} digits={2} /></td>
                    <td className="num"><Stat stat={r.logR2} digits={2} /></td>
                  </>
                )}
              </>
            )
          }}
        />
      </div>
      {full && <p className="mt-2 text-xs text-gray-500">Brackets are 95% bootstrap intervals.</p>}
    </Panel>
  )
}
