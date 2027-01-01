import React, { useEffect, useRef, useState } from 'react'
import { useConfig } from '../context/ConfigContext'
import { getForecast, getSummary } from '../services/datect'
import FilterBar from '../components/forecast/FilterBar'
import ForecastCard from '../components/forecast/ForecastCard'
import SpikeRiskCard from '../components/forecast/SpikeRiskCard'
import LatestMeasurementCard from '../components/forecast/LatestMeasurementCard'
import GroundDataChart from '../components/forecast/GroundDataChart'
import MoreDetail from '../components/forecast/MoreDetail'
import AllSitesTable from '../components/forecast/AllSitesTable'
import { storedSite, storeSite } from '../lib/storedSite'
import Caution from '../components/ui/Caution'

const SLOW_MS = 3000

/** Sampled often, year after year. */
const DEFAULT_SITE = 'Long Beach'

export default function Forecast() {
  const { config } = useConfig()
  const [site, setSite] = useState(() => storedSite(config.sites) ?? DEFAULT_SITE)
  const [week, setWeek] = useState(config.latestWeek)
  const [forecast, setForecast] = useState(null)
  const [summary, setSummary] = useState(null)
  const [summaryError, setSummaryError] = useState(null)
  const [loading, setLoading] = useState(true)
  const [slow, setSlow] = useState(false)
  const [error, setError] = useState(null)
  const [settled, setSettled] = useState(false)
  const latest = useRef(0)

  useEffect(() => {
    let cancelled = false
    getSummary()
      .then((s) => !cancelled && setSummary(s))
      .catch((e) => !cancelled && setSummaryError(e?.message || String(e)))
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    const id = ++latest.current
    setLoading(true)
    setSlow(false)
    setError(null)
    const timer = setTimeout(() => latest.current === id && setSlow(true), SLOW_MS)
    getForecast(site, week)
      .then((f) => latest.current === id && (setForecast(f), setLoading(false), setSettled(true)))
      .catch(
        (e) =>
          latest.current === id &&
          (setForecast(null), setError(e?.message || String(e)), setLoading(false), setSettled(true)),
      )
      .finally(() => clearTimeout(timer))
    return () => clearTimeout(timer)
  }, [site, week])

  const chooseSite = (s) => {
    setSite(s)
    storeSite(s)
  }

  return (
    <div className="space-y-4">
      <FilterBar
        config={config}
        summary={summary}
        site={site}
        week={week}
        anchorDate={loading ? null : forecast?.anchorDate ?? null}
        onSite={chooseSite}
        onWeek={setWeek}
      />
      {loading && slow && <p className="text-xs text-gray-500">Computing forecast; this can take a minute.</p>}
      {error && <Caution>{error}</Caution>}
      {summaryError && <Caution>The track record could not be loaded: {summaryError}</Caution>}
      {forecast && (
        <div className={`grid grid-cols-1 md:grid-cols-3 gap-3 ${loading ? 'opacity-60' : ''}`}>
          <ForecastCard forecast={forecast} summary={summary} config={config} />
          <SpikeRiskCard forecast={forecast} summary={summary} config={config} />
          <LatestMeasurementCard forecast={forecast} config={config} />
        </div>
      )}
      <GroundDataChart site={site} week={week} forecast={forecast} config={config} loading={loading} />
      {forecast && <MoreDetail forecast={forecast} summary={summary} config={config} loading={loading} />}
      <AllSitesTable week={week} site={site} ready={settled} config={config} summary={summary} onSelectSite={chooseSite} />
    </div>
  )
}
