import React from 'react'
import Panel from './ui/Panel'
import { liveScoreText } from '../lib/copy'
import { formatDate } from '../lib/format'

/** The live forecasts' record: only forecasts saved before the lab result was public count. */
export default function LiveScore({ score, config }) {
  return (
    <Panel className="p-5">
      <h2 className="text-base font-semibold">How the live forecasts are doing</h2>
      <div className="mt-2 text-sm text-gray-700 space-y-1">
        {liveScoreText(score, config.spikeThreshold).map((line) => <p key={line}>{line}</p>)}
      </div>
      <p className="text-xs text-gray-500 mt-2">
        Since {formatDate(score.since)}. Only forecasts saved before the lab result was published count.
      </p>
    </Panel>
  )
}
