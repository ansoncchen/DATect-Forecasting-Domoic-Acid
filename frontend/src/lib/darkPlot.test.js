import { describe, expect, it } from 'vitest'
import { darkPlot } from './darkPlot'
import { BLUE, INK } from './colors'
import { PLOT_LAYOUT } from '../utils/plotConfig'

describe('darkPlot', () => {
  it('swaps nested colours and keeps the data, without touching the original', () => {
    const x = ['2026-01-01', '2026-01-08']
    const trace = { x, y: [1, null], name: 'white', marker: { color: 'white', line: { color: INK } }, error_y: { color: BLUE } }
    const [dark] = darkPlot([null, trace].slice(1))
    expect(dark.x).toBe(x)
    expect(dark.marker).toEqual({ color: '#262626', line: { color: '#ededed' } })
    expect(dark.error_y.color).toBe('#56b4e9')
    expect(trace.marker.color).toBe('white')
  })

  it('leaves no light surface or dark text in the shared layout', () => {
    const text = JSON.stringify(darkPlot(PLOT_LAYOUT))
    expect(text).not.toContain('"white"')
    expect(text).not.toContain(INK)
  })
})
