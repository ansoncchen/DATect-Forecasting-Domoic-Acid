// Plotly component with only scatter traces, the one type this app draws (built into
// the core). The full plotly.js build also ships 3D/WebGL, map and finance traces.
import { createElement } from 'react'
import Plotly from 'plotly.js/lib/core'
import createPlotlyComponent from 'react-plotly.js/factory'
import { darkPlot } from '../lib/darkPlot'
import { useTheme } from '../lib/theme'

const Chart = createPlotlyComponent(Plotly)

/** Charts are written in light colours; dark mode swaps them here. */
export default function Plot({ data, layout, ...props }) {
  const dark = useTheme() === 'dark'
  return createElement(Chart, { ...props, data: dark ? darkPlot(data) : data, layout: dark ? darkPlot(layout) : layout })
}
