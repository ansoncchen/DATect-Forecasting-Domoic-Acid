// Fetchers: each returns a Promise of a view model and rejects with Error(detail).
import {
  toConfig, toForecast, toAllSites, toHistory, toSummary, toTrackRecord, toLive,
} from './contract'

// Same-origin by default: in production the backend serves the built site, and in
// development Vite proxies /api to the backend (vite.config.js). VITE_API_URL overrides.
const API_BASE_URL = import.meta.env.VITE_API_URL || ''
const TIMEOUT_MS = 600000 // slow on-demand forecasts: an unprecomputed week, the all-sites call

/** GET, or POST when there is a `body`. */
async function request(path, { params, body } = {}) {
  const query = params ? `?${new URLSearchParams(params)}` : ''
  const post = body && {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }
  let response
  try {
    response = await fetch(`${API_BASE_URL}${path}${query}`, { signal: AbortSignal.timeout(TIMEOUT_MS), ...post })
  } catch (error) {
    throw new Error(error.name === 'TimeoutError' ? 'The server took too long to answer.' : 'Could not reach the server.')
  }
  const data = await response.json().catch(() => null) // a proxy's error page is HTML
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : `The server answered with error ${response.status}.`)
  }
  if (data === null) throw new Error('The server\'s answer could not be read.')
  return data
}

export async function getConfig() {
  const [rawConfig, rawSites] = await Promise.all([request('/api/config'), request('/api/sites')])
  return toConfig(rawConfig, rawSites)
}

/** A failed forecast is HTTP 200 with success: false; it resolves with `error` set. */
export async function getForecast(site, date) {
  const body = { date, site, task: 'regression', model: 'ensemble' }
  return toForecast(await request('/api/forecast/enhanced', { body }))
}

export async function getAllSites(date) {
  return toAllSites(await request('/api/forecast/all', { params: { date, model: 'ensemble' } }))
}

/** Every real measurement at `site` from `since` (an ISO date) on, with the forecast made for it. */
export async function getSiteHistory(site, since) {
  return toHistory(await request(`/api/sites/${encodeURIComponent(site)}/history`, { params: { since } }))
}

/** The coming week's forecasts and their score so far, from the daily update. */
export async function getLive() {
  return toLive(await request('/api/live'))
}

export async function getSummary() {
  return toSummary(await request('/api/metrics/summary'))
}

export async function getTrackRecord(windowName) {
  return toTrackRecord(await request('/api/track-record', { params: { window: windowName } }))
}

/** A Data explorer chart drawn by the server: Plotly `data` and `layout`. `site` is null for every site. */
export async function getVisualization(type, site) {
  const path = site ? `${type}/${encodeURIComponent(site)}` : type
  return (await request(`/api/visualizations/${path}`)).plot
}
