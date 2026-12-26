import React, { useEffect, useState } from 'react'
import { format } from 'date-fns'
import { Link } from 'react-router-dom'
import { useConfig } from '../context/ConfigContext'
import { getLive, getSummary } from '../services/datect'
import Panel from '../components/ui/Panel'
import Caution from '../components/ui/Caution'
import LevelTag from '../components/ui/LevelTag'
import More from '../components/ui/More'
import LiveScore from '../components/LiveScore'
import { daysBetween, formatDate, formatValue } from '../lib/format'
import { falseAlarmText } from '../lib/copy'
import { levelKey, siteReliability, updatesStopped } from '../lib/risk'

const link = 'underline hover:text-gray-900'

function ForecastCells({ row, config }) {
  if (row.value == null) return <td colSpan={2} className="pr-3 text-gray-500">No recent result, so no forecast</td>
  return (
    <>
      <td className="pr-3">
        <span className="font-medium">{formatValue(row.value)}</span>{' '}
        {row.band && <span className="block sm:inline text-xs sm:text-sm text-gray-500 sm:whitespace-nowrap">(likely {formatValue(row.band.lo)}–{formatValue(row.band.hi)})</span>}
      </td>
      <td className="pr-3"><LevelTag level={levelKey(row.alert)} config={config} /></td>
    </>
  )
}

function BeachTable({ live, holdout, config }) {
  return (
    <div className="overflow-x-auto mt-3">
      <table className="w-full text-sm tabular-nums">
        <thead className="text-left text-xs text-gray-500 border-b border-gray-200">
          <tr>
            <th className="py-2 pr-3 font-normal">Beach</th>
            <th className="pr-3 font-normal">Last lab result</th>
            <th className="pr-3 font-normal">Forecast</th>
            <th className="pr-3 font-normal">Rise alert</th>
          </tr>
        </thead>
        <tbody>
          {live.sites.map((row) => (
            <tr key={row.site} className="border-b border-gray-100 last:border-0 align-top [&>td]:py-2">
              <td className="py-2 pr-3">
                {row.site}
                {row.value != null && siteReliability(holdout?.perSite[row.site]) === 'weak' && (
                  <span className="block sm:inline sm:ml-1.5 text-xs text-gray-500">less reliable</span>
                )}
              </td>
              <td className="pr-3">
                {row.lastMeasurement ? (
                  <>
                    {row.lastMeasurement.printed}{' '}
                    <span className="block sm:inline text-xs sm:text-sm text-gray-500">
                      {row.lastMeasurement.species.toLowerCase()}, {formatDate(row.lastMeasurement.date)}
                    </span>
                  </>
                ) : (
                  <span className="text-gray-500">none public</span>
                )}
              </td>
              <ForecastCells row={row} config={config} />
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function ThisWeek() {
  const { config } = useConfig()
  const [live, setLive] = useState(null)
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState(null)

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

  const today = format(new Date(), 'yyyy-MM-dd')
  const holdout = summary?.reliability?.holdout
  return (
    <div className="space-y-5">
      <Panel className="p-5">
        <h1 className="text-xl font-semibold">Toxin forecast for {formatDate(live.target)}</h1>
        <p className="text-sm text-gray-600 mt-1">
          Domoic acid in shellfish one week ahead, made on {formatDate(live.issued)}. Levels are in
          µg/g; harvests close at {config.spikeThreshold}.
        </p>
        <p className="text-sm text-gray-900 mt-2">
          An experiment, not safety advice. Before harvesting, check the official maps
          for <a className={link} href="https://fortress.wa.gov/doh/biotoxin/biotoxin.html">Washington</a> and{' '}
          <a className={link} href="https://www.oregon.gov/oda/food-safety/shellfish/pages/shellfish-closures.aspx">Oregon</a>.
        </p>
        {updatesStopped(live.issued, today) && (
          <Caution>
            Updates have stopped: these forecasts are {daysBetween(live.issued, today)} days old.
          </Caution>
        )}
        <BeachTable live={live} holdout={holdout} config={config} />
        <p className="text-xs text-gray-500 mt-3">
          A beach gets a forecast when its last public result is at most {live.maxResultAgeDays} days old. &quot;&lt;&quot;
          means too little toxin to measure. A result is for the species named: razor clams and mussels at the same beach
          can differ, and the forecast does not tell them apart.
        </p>
        {holdout && (
          <p className="text-xs text-gray-500 mt-1">{falseAlarmText(holdout.overall, config.windows.holdout.label)}</p>
        )}
        <More summary="Recent lab results" className="mt-4 pt-3 border-t border-gray-200">
          <ul className="text-sm text-gray-700 space-y-1 tabular-nums">
            {live.sites.filter((s) => s.lastMeasurement).map((s) => (
              <li key={s.site}>
                <span className="font-medium">{s.site}:</span>{' '}
                {s.recentMeasurements.map((m) => `${m.printed} (${m.species.toLowerCase()}, ${formatDate(m.date)})`).join(', ')}
              </li>
            ))}
          </ul>
        </More>
      </Panel>
      <LiveScore score={live.score} config={config} />
      <p className="text-xs text-gray-500">
        Lab results: <a className={link} href="https://wdfw.wa.gov/fishing/basics/domoic-acid">Washington Department of Fish and Wildlife</a>{' '}
        and <a className={link} href="https://www.oregon.gov/oda/Documents/Publications/FoodSafety/CurrentBiotoxinData.pdf">Oregon Department of Agriculture</a>.
        Washington results: This is a reproduction of a Washington Department of Fish and Wildlife document and is not the
        official document or regulations of the Washington Department of Fish and Wildlife. The accuracy of the
        reproduction cannot be guaranteed by WDFW.
      </p>
    </div>
  )
}
