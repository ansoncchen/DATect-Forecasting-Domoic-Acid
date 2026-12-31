import React, { useEffect, useRef, useState } from 'react'
import Plot from '../utils/Plot'
import { getVisualization } from '../services/datect'
import { plotConfig, getPlotFilename } from '../utils/plotConfig'
import { useConfig } from '../context/ConfigContext'
import Panel from '../components/ui/Panel'
import Caution from '../components/ui/Caution'

const VISUALIZATIONS = [
  ['waterfall', 'Toxin at every site'],
  ['comparison', 'Toxin and algae over time'],
]

const DESCRIPTIONS = {
  waterfall:
    'Toxin over time at every site, north at the top. Each line sits at its site\'s latitude, and peaks are toxin events. Weeks between samples are filled in.',
  comparison:
    'Domoic acid and Pseudo-nitzschia, the algae that produce it, at one site. Both are scaled to 0–1 so you can compare their timing. Weeks between samples are filled in. Algae counts end in 2023.',
}

// Server-rendered layouts carry a fixed width; drop it so the figure fills its panel and redraws on resize.
const fitted = (layout) => ({ ...layout, autosize: true, width: undefined })

export default function DataExplorer() {
  const { config } = useConfig()
  const [type, setType] = useState('waterfall')
  const [site, setSite] = useState(config.sites[0])
  const [plot, setPlot] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const latest = useRef(0)

  const oneSite = type === 'comparison'

  useEffect(() => {
    const id = ++latest.current
    setLoading(true)
    setError(null)
    getVisualization(type, oneSite ? site : null)
      .then((p) => latest.current === id && setPlot(p))
      .catch((e) => latest.current === id && (setPlot(null), setError(e?.message || String(e))))
      .finally(() => latest.current === id && setLoading(false))
  }, [type, oneSite, site])

  const renderPlot = () => {
    if (error) return <Caution>{error}</Caution>
    if (!plot) return <p className="text-sm text-gray-500">Loading</p>
    return (
      <Plot
        data={plot.data}
        layout={fitted(plot.layout)}
        config={{
          ...plotConfig,
          toImageButtonOptions: {
            ...plotConfig.toImageButtonOptions,
            filename: getPlotFilename(`${type}_${oneSite ? site : 'all-sites'}`),
          },
        }}
        useResizeHandler
        style={{ width: '100%' }}
      />
    )
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold">Data explorer</h1>
        <p className="text-sm text-gray-700 mt-1 max-w-3xl">
          Two charts of the measurements behind the forecasts: the toxin, and the algae that make it.
        </p>
      </div>

      <Panel className="px-4 py-3 space-y-3">
        <div>
          <div className="text-xs text-gray-500 mb-1" id="viz-label">Chart</div>
          <div
            role="group"
            aria-labelledby="viz-label"
            className="flex flex-wrap gap-1 text-xs"
          >
            {VISUALIZATIONS.map(([k, label]) => (
              <button
                key={k}
                type="button"
                aria-pressed={k === type}
                className={`px-2 py-1 border border-gray-300 rounded ${
                  k === type ? 'bg-gray-100 text-gray-900' : 'text-gray-600 hover:bg-gray-50'
                }`}
                onClick={() => setType(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <p className="text-sm text-gray-600 max-w-3xl">{DESCRIPTIONS[type]}</p>

        {oneSite && (
          <div>
            <label htmlFor="site" className="block text-xs text-gray-500 mb-1">Site</label>
            <select
              id="site"
              value={site}
              onChange={(e) => setSite(e.target.value)}
              className="px-2 py-1.5 border border-gray-300 rounded text-sm min-w-[14rem] max-w-full bg-white"
            >
              {config.sites.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
        )}
      </Panel>

      <Panel className={`p-4 ${loading && plot ? 'opacity-60' : ''}`}>{renderPlot()}</Panel>
    </div>
  )
}
