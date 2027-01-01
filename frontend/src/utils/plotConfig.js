import { format } from 'date-fns'
import { INK } from '../lib/colors'

/** What every chart's layout shares. */
export const PLOT_LAYOUT = {
  hovermode: 'closest',
  plot_bgcolor: 'white',
  paper_bgcolor: 'white',
  font: { family: '"Noto Sans", "Segoe UI", Tahoma, sans-serif', size: 12, color: INK },
  hoverlabel: { bgcolor: 'white', bordercolor: '#8c8c8c', font: { color: INK } },
}

/** Axis lines and grid, drawn like the tables' frames. */
export const PLOT_AXIS = { linecolor: '#333333', tickcolor: '#333333', gridcolor: '#e6e6e6', zeroline: false }

/** The forecast charts' toolbar. */
export const PLOT_CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] }

/** Data explorer's toolbar, with a high-resolution image download. */
export const plotConfig = {
  responsive: true,
  displayModeBar: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d', 'autoScale2d'],
  toImageButtonOptions: {
    format: 'png',
    filename: 'datect_plot',
    scale: 10
  }
}

export const getPlotFilename = (prefix = 'datect') => {
  return `${prefix}_${format(new Date(), 'yyyy-MM-dd')}`
}