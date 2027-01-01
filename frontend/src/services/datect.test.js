import { afterEach, describe, it, expect, vi } from 'vitest'
import { getForecast, getSiteHistory, getTrackRecord, getVisualization } from './datect'
import trackRecordFixture from './__fixtures__/track_record.json'

afterEach(() => vi.unstubAllGlobals())

function answer(body, init) {
  const fetch = vi.fn().mockResolvedValue(new Response(typeof body === 'string' ? body : JSON.stringify(body), init))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

describe('requests', () => {
  it('asks for history from the date it is given, so weeks before 2019 have a chart', async () => {
    const fetch = answer({ site: 'Coos Bay', rows: [] })
    await getSiteHistory('Coos Bay', '2003-01-06')
    expect(fetch.mock.calls[0][0]).toBe('/api/sites/Coos%20Bay/history?since=2003-01-06')
  })
  it('posts the forecast request as JSON', async () => {
    const fetch = answer({ success: false, site: 'Newport', forecast_date: '2023-12-25', error: 'boom' })
    expect((await getForecast('Newport', '2023-12-25')).error).toBe('boom')
    const [url, options] = fetch.mock.calls[0]
    expect(url).toBe('/api/forecast/enhanced')
    expect(options).toMatchObject({ method: 'POST', headers: { 'Content-Type': 'application/json' } })
    expect(JSON.parse(options.body)).toEqual({ date: '2023-12-25', site: 'Newport', task: 'regression', model: 'ensemble' })
  })
  it('names the track record window', async () => {
    const fetch = answer(trackRecordFixture)
    await getTrackRecord('recent')
    expect(fetch.mock.calls[0][0]).toBe('/api/track-record?window=recent')
  })
  it('asks for one site\'s chart or the chart of every site', async () => {
    const fetch = answer({ success: true, plot: { data: [], layout: {} } })
    expect(await getVisualization('comparison', 'Coos Bay')).toEqual({ data: [], layout: {} })
    expect(fetch.mock.calls[0][0]).toBe('/api/visualizations/comparison/Coos%20Bay')
    const all = answer({ success: true, plot: {} })
    await getVisualization('waterfall', null)
    expect(all.mock.calls[0][0]).toBe('/api/visualizations/waterfall')
  })
})

describe('failed requests', () => {
  const failure = () => getSiteHistory('Newport', '2003-01-06')
  it('shows the API\'s own message', async () => {
    answer({ detail: 'Unknown site: Newport' }, { status: 404 })
    await expect(failure()).rejects.toThrow(/^Unknown site: Newport$/)
  })
  it('gives the status for a list of details or a proxy\'s HTML page', async () => {
    answer({ detail: [{ msg: 'bad date' }] }, { status: 422 })
    await expect(failure()).rejects.toThrow('The server answered with error 422.')
    answer('<html>Bad gateway</html>', { status: 502 })
    await expect(failure()).rejects.toThrow('The server answered with error 502.')
  })
  it('rejects a page that is not JSON', async () => {
    answer('<html></html>')
    await expect(failure()).rejects.toThrow('could not be read')
  })
  it('tells a timeout from a lost connection', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new DOMException('signal timed out', 'TimeoutError')))
    await expect(failure()).rejects.toThrow('took too long')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await expect(failure()).rejects.toThrow('Could not reach the server.')
  })
})
