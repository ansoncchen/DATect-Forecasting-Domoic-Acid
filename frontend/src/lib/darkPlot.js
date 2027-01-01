import { BLUE, GREEN, INK, RED } from './colors'

/** Chart colours on a dark surface: the same hues, lighter. */
const DARK = {
  white: '#262626',
  [INK]: '#ededed',
  [BLUE]: '#56b4e9',
  [RED]: '#ff9248',
  [GREEN]: '#2fc79a',
  '#4f86ad': '#7fb2d6',
  'rgba(0,114,178,0.17)': 'rgba(86,180,233,0.17)',
  'rgba(0,114,178,0.38)': 'rgba(86,180,233,0.38)',
  '#333333': '#c8c8c8',
  '#e6e6e6': '#3d3d3d',
  '#8c8c8c': '#9a9a9a',
}

/** A Plotly figure's data or layout with its light colours swapped. Data columns are left alone. */
export function darkPlot(part) {
  if (typeof part === 'string') return DARK[part] ?? part
  if (Array.isArray(part)) return typeof part.find((v) => v != null) === 'object' ? part.map(darkPlot) : part
  if (part && typeof part === 'object') {
    return Object.fromEntries(Object.entries(part).map(([key, value]) => [key, darkPlot(value)]))
  }
  return part
}
