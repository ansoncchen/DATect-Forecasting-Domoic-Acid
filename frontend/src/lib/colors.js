/**
 * Colour-blind-safe (Okabe-Ito). Blue is model output, orange-red the 20 ug/g line, amber cautions.
 * Text is never drawn in them: a mark beside it carries the colour.
 */
export const BLUE = '#0072b2'
export const RED = '#c45500'
export const AMBER = '#e69f00'
export const INK = '#1a1a1a'
export const GREEN = '#009e73'

/** Level squares and chart ticks share these so the card and the chart cannot drift. */
export const LEVEL_COLORS = { Quiet: '#c4c4c4', Watch: '#f6d88c', Warning: AMBER, Already: '#d55e00' }
