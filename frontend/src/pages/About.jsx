import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useConfig } from '../context/ConfigContext'
import { getSummary } from '../services/datect'
import { formatPct, formatValue } from '../lib/format'
import { siteReliability } from '../lib/risk'
import Panel from '../components/ui/Panel'
import Caution from '../components/ui/Caution'

export default function About() {
  const { config, error } = useConfig()
  if (error) return <Caution>{error}</Caution>
  if (!config) return <p className="text-sm text-gray-500">Loading</p>
  return <AboutPage config={config} />
}

function Section({ title, children }) {
  return (
    <Panel className="p-5">
      <h2 className="text-base font-semibold">{title}</h2>
      <div className="mt-2 text-sm text-gray-700 space-y-2 leading-relaxed">{children}</div>
    </Panel>
  )
}

function AboutPage({ config }) {
  const [summary, setSummary] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let live = true
    getSummary()
      .then((s) => live && setSummary(s))
      .catch(() => live && setFailed(true))
    return () => {
      live = false
    }
  }, [])

  const threshold = config.spikeThreshold
  const holdout = summary?.reliability?.holdout
  const holdoutLabel = config.windows.holdout.label
  const mae = summary?.headline?.overall?.mae
  const weakSites = holdout ? config.sites.filter((s) => siteReliability(holdout.perSite[s]) === 'weak') : []

  return (
    <div className="max-w-3xl space-y-5">
      <h1 className="text-xl font-semibold">About DATect</h1>

      <Section title="What this is">
        <p>
          Domoic acid is a natural toxin made by some algae (<i>Pseudo-nitzschia</i>). Shellfish such as razor clams and
          mussels take it up, and eating them can cause amnesic shellfish poisoning. Washington and Oregon close shellfish
          harvests when the toxin reaches {threshold} µg/g.
        </p>
        <p>
          DATect is a research project that forecasts next week&apos;s toxin level at beaches on the Washington and
          Oregon coast. Every day it reads the states&apos; newest lab results and makes new forecasts. The Past weeks
          page shows how it would have done since 2003.
        </p>
      </Section>

      <Section title="How to read a forecast">
        <ul className="list-disc pl-5 space-y-1.5">
          <li>
            <span className="font-medium">How much toxin next week?</span> The forecast and its likely range: across all
            sites, about {formatPct(config.bandLevel)} of measurements land inside that range.
          </li>
          <li>
            <span className="font-medium">Any sign of a sudden rise?</span> A separate alert for jumps from below{' '}
            {threshold} µg/g to {threshold} or more, which the forecast alone tends to miss. It reads Quiet, Watch or
            Warning.
          </li>
          <li>
            <span className="font-medium">What was measured last?</span> The latest lab results and how old they are. A
            forecast without a recent sample deserves less trust.
          </li>
        </ul>
      </Section>

      <Section title="How it works">
        <p>
          Each forecast comes from a random forest, a machine-learning model made of many decision trees. It is the
          same model with the same settings at every beach, retrained for each forecast on that beach&apos;s past
          weeks. It learns from the last few toxin measurements and the time of year. Every forecast uses only data
          that was available a week before the measurement it predicts.
        </p>
        <p className="text-gray-600">
          Data: shellfish toxin monitoring by the Washington Department of Fish and Wildlife, the Oregon Department of
          Agriculture and partners. An earlier version also used satellite, climate,
          river and algae data; they made the forecast no more accurate and could not be kept up to date.
        </p>
      </Section>

      <Section title="How well it works">
        {holdout ? (
          <p>
            In {holdoutLabel}, years held out when the model was chosen, forecasts were off by{' '}
            {mae ? `${formatValue(mae.value)} µg/g` : 'a few µg/g'} on average. The alert caught {holdout.overall.onsets.caught}{' '}
            of {holdout.overall.onsets.n} sudden rises to {threshold} µg/g, and {holdout.overall.alarms.followed} of its{' '}
            {holdout.overall.alarms.n} alarms were followed by one; {holdout.overall.alarms.falseNearMiss} of the other{' '}
            {holdout.overall.alarms.n - holdout.overall.alarms.followed} came close (10–20 µg/g).
          </p>
        ) : (
          <p>{failed ? 'Track record figures are unavailable right now.' : 'Loading the track record.'}</p>
        )}
        <p>
          The <Link to="/track-record" className="underline">Track record</Link> page has the details for every site.
        </p>
      </Section>

      <Section title="Limits">
        <ul className="list-disc pl-5 space-y-1.5">
          <li>
            Some beaches have no current forecast, because no recent lab result is public for them. Newer Oregon results are
            dated by the lab report, a few days after the sample was taken.
          </li>
          {weakSites.length > 0 && (
            <li>
              Forecasts are less reliable at {weakSites.join(' and ')}, where measurements often landed outside the likely
              range.
            </li>
          )}
          <li>
            The alert&apos;s score is not a probability. The Track record page shows how often weeks at each alert level
            were actually followed by a rise.
          </li>
          <li>Not for making real harvest decisions: always follow official closure notices.</li>
        </ul>
      </Section>
    </div>
  )
}
