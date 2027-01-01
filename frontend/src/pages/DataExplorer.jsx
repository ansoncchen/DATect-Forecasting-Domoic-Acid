import React, { useEffect, useRef, useState } from 'react'
import Plot from '../utils/Plot'
import { getVisualization } from '../services/datect'
import { PLOT_AXIS, PLOT_LAYOUT, plotConfig, getPlotFilename } from '../utils/plotConfig'
import { GREEN, INK } from '../lib/colors'
import { useConfig } from '../context/ConfigContext'
import Panel from '../components/ui/Panel'
import Caution from '../components/ui/Caution'

const VISUALIZATIONS = [
  ['waterfall', 'Toxin at every site'],
  ['comparison', 'Toxin and algae over time'],
]

const DESCRIPTIONS = {
  waterfall:
    'Toxin over time at every site, north at the top. Lines are spaced by latitude, and peaks are toxin events; the gray bars show 20, 50 and 100 µg/g. Weeks between samples are filled in.',
  comparison:
    'Domoic acid and Pseudo-nitzschia, the algae that produce it, at one site. Both are scaled to 0–1 so you can compare their timing. Weeks between samples are filled in. Algae counts end in 2023.',
}

// The server's charts carry their own colours, title and width. Redraw them in the page's style here:
// backend/visualizations.py is part of the forecast store's hash, so a change there makes the store stale.
function styled({ data, layout }, type) {
  const names = data.filter((t) => t.name).map((t) => t.name)
  const axis = (a) => ({ ...a, ...PLOT_AXIS })
  return {
    data: data.map((t) => {
      if (type === 'waterfall') return t.name ? { ...t, line: { width: 1, color: INK } } : t
      return { ...t, line: { width: 1.5, color: t === data[0] ? INK : GREEN } }
    }),
    layout: {
      ...layout,
      ...PLOT_LAYOUT,
      hovermode: layout.hovermode,
      title: undefined,
      autosize: true,
      width: undefined,
      xaxis: axis(layout.xaxis),
      yaxis: type === 'waterfall' ? { ...axis(layout.yaxis), title: undefined, ticktext: names, ticksuffix: ' ', ticklen: 4 } : axis(layout.yaxis),
      showlegend: type !== 'waterfall',
      legend: { orientation: 'h', y: 1.08, x: 0 },
      margin: { l: type === 'waterfall' ? 104 : 56, r: 12, t: 24, b: 44 },
    },
  }
}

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
      .then((p) => latest.current === id && setPlot({ ...p, type }))
      .catch((e) => latest.current === id && (setPlot(null), setError(e?.message || String(e))))
      .finally(() => latest.current === id && setLoading(false))
  }, [type, oneSite, site])

  const renderPlot = () => {
    if (error) return <Caution>{error}</Caution>
    if (!plot) return <p className="text-sm text-gray-500">Loading</p>
    const { data, layout } = styled(plot, plot.type)
    return (
      <Plot
        data={data}
        layout={layout}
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
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold">Data explorer</h1>
        <p className="text-sm text-gray-700 mt-1 max-w-3xl">
          Two charts of the measurements behind the forecasts: the toxin, and the algae that make it.
        </p>
      </div>

      <Panel className="px-3 py-2 space-y-3">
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
                className="btn"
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
              className="field min-w-[14rem]"
            >
              {config.sites.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </div>
        )}
      </Panel>

      <Panel className={`bg-white ${loading && plot ? 'opacity-60' : ''}`}>{renderPlot()}</Panel>
    </div>
  )
}
