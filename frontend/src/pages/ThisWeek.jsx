import React, { useEffect, useRef, useState } from 'react'
import { format } from 'date-fns'
import { Link } from 'react-router-dom'
import { useConfig } from '../context/ConfigContext'
import { getLive, getSummary } from '../services/datect'
import Caution from '../components/ui/Caution'
import LevelTag from '../components/ui/LevelTag'
import SiteTable from '../components/ui/SiteTable'
import BeachDetail from '../components/BeachDetail'
import LiveScore from '../components/LiveScore'
import { daysBetween, formatDate, formatPct, formatValue } from '../lib/format'
import { falseAlarmText } from '../lib/copy'
import { levelKey, siteReliability, updatesStopped } from '../lib/risk'

const link = 'underline hover:text-gray-900'

function BeachCells({ row, config }) {
  const last = row.lastMeasurement
  const old = row.value == null ? 'text-gray-500' : ''
  return (
    <>
      <td className={`text-right ${old}`}>
        {last ? last.printed : 'none public'}
        {last && <span className="block text-xs">{last.species.toLowerCase()}, {formatDate(last.date)}</span>}
      </td>
      {row.value == null ? (
        <td colSpan={2} className="text-gray-500">No recent result, so no forecast</td>
      ) : (
        <>
          <td className="num">
            {formatValue(row.value)}
            {row.band && <span className="block text-xs">{formatValue(row.band.lo)}–{formatValue(row.band.hi)}</span>}
          </td>
          <td><LevelTag level={levelKey(row.alert)} config={config} /></td>
        </>
      )}
    </>
  )
}

const HEADS = [['Last result', 'num'], ['Forecast', 'num'], ['Rise alert']]

/** The beach with the highest forecast, which the page opens on. */
const highest = (sites) => sites.reduce((a, b) => ((b.value ?? -1) > (a.value ?? -1) ? b : a)).site

export default function ThisWeek() {
  const { config } = useConfig()
  const [live, setLive] = useState(null)
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState(null)
  const [site, setSite] = useState(null)
  const detail = useRef(null)

  useEffect(() => {
    let shown = true
    getLive()
      .then((l) => shown && setLive(l))
      .catch((e) => shown && setError(e?.message || String(e)))
    getSummary()
      .then((s) => shown && setSummary(s))
      .catch(() => {}) // the forecasts stand without the test-years sentence
    return () => {
      shown = false
    }
  }, [])

  if (error) {
    return (
      <Caution>
        {error} The <Link to="/past" className={link}>Past weeks</Link> page still works.
      </Caution>
    )
  }
  if (!live) return <p className="text-sm text-gray-500">Loading</p>

  const chosen = site ?? highest(live.sites)
  const choose = (name) => {
    setSite(name)
    // Stacked, the chosen beach is below the table: bring it into view
    if (!window.matchMedia('(min-width: 1120px)').matches) detail.current.scrollIntoView({ behavior: 'smooth' })
  }
  const today = format(new Date(), 'yyyy-MM-dd')
  const holdout = summary?.reliability?.holdout
  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg">Toxin forecast for {formatDate(live.target)}</h1>
        <p className="text-sm">
          Domoic acid in shellfish one week ahead, made on {formatDate(live.issued)}. Levels are in
          µg/g; harvests close at {config.spikeThreshold}.
        </p>
        <p className="text-sm font-bold mt-1">
          An experiment, not safety advice. Before harvesting, check the official maps
          for <a className={link} href="https://fortress.wa.gov/doh/biotoxin/biotoxin.html">Washington</a> and{' '}
          <a className={link} href="https://www.oregon.gov/oda/food-safety/shellfish/pages/shellfish-closures.aspx">Oregon</a>.
        </p>
        {updatesStopped(live.issued, today) && (
          <Caution>
            Updates have stopped: these forecasts are {daysBetween(live.issued, today)} days old.
          </Caution>
        )}
      </div>
      <div className="grid grid-cols-1 min-[1120px]:grid-cols-2 gap-3 items-start">
        <div className="min-w-0 space-y-4">
          <div>
            <div className="flex items-center min-h-[1.75rem] mb-1 text-sm">Select a beach to see its chart.</div>
            <SiteTable
              sites={live.sites.map((s) => s.site)}
              selected={chosen}
              onSelect={choose}
              name="Beach"
              heads={HEADS}
              cells={(name) => <BeachCells row={live.sites.find((s) => s.site === name)} config={config} />}
              tag={(name) => live.sites.find((s) => s.site === name).value != null
                && siteReliability(holdout?.perSite[name]) === 'weak'
                && <span className="block text-xs text-gray-500">less reliable</span>}
            />
            <div className="mt-2 text-xs text-gray-600 space-y-1">
              <p>
                Under each forecast is its likely range: about {formatPct(config.bandLevel)} of results land inside it.
                A beach gets a forecast when its last public result is at most {live.maxResultAgeDays} days
                old. &quot;&lt;&quot; means too little toxin to measure.
              </p>
              <p>
                The rise alert looks separately for a sudden jump to {config.spikeThreshold} or more, so it can be on when the
                forecast is low. {holdout && falseAlarmText(holdout.overall, config.windows.holdout.label)}
              </p>
              <p>
                A result is for the species named: razor clams and mussels at the same beach can differ, and the forecast
                does not tell them apart.
              </p>
            </div>
          </div>
          <LiveScore score={live.score} config={config} />
        </div>
        <div ref={detail} className="min-w-0">
          <BeachDetail row={live.sites.find((s) => s.site === chosen)} live={live} reliability={holdout?.perSite[chosen]} config={config} />
        </div>
      </div>
      <p className="pt-2 border-t border-gray-300 text-xs text-gray-600">
        Lab results: <a className={link} href="https://wdfw.wa.gov/fishing/basics/domoic-acid">Washington Department of Fish and Wildlife</a>{' '}
        and <a className={link} href="https://www.oregon.gov/oda/Documents/Publications/FoodSafety/CurrentBiotoxinData.pdf">Oregon Department of Agriculture</a>.
        Washington results: This is a reproduction of a Washington Department of Fish and Wildlife document and is not the
        official document or regulations of the Washington Department of Fish and Wildlife. The accuracy of the
        reproduction cannot be guaranteed by WDFW.
      </p>
    </div>
  )
}
