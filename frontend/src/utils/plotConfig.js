import { format } from 'date-fns'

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