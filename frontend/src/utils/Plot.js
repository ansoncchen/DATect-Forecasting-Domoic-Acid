// Plotly component with only scatter traces, the one type this app draws (built into
// the core). The full plotly.js build also ships 3D/WebGL, map and finance traces.
import Plotly from 'plotly.js/lib/core'
import createPlotlyComponent from 'react-plotly.js/factory'

export default createPlotlyComponent(Plotly)
