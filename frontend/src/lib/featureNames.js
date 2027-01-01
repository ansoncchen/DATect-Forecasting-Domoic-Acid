const NAMES = {
  last_observed_da_raw: 'Last measured DA',
  weeks_since_last_spike: 'Weeks since last spike',
  month: 'Month of year',
  sin_day_of_year: 'Time of year (sine)',
  cos_day_of_year: 'Time of year (cosine)',
  da_raw_prev_obs_diff_1_2: 'Change between the last two measurements',
}

const ROLLING = { max: 'Highest', mean: 'Average', std: 'Swings in' }

const ORDINAL_BACK = { 1: 'Previous measurement (1 back)', 2: 'Measurement before last (2 back)' }

/**
 * Plain words for a model feature name; an unknown name comes back unchanged.
 * @param {string} name
 * @returns {string}
 */
export function featureLabel(name) {
  if (NAMES[name]) return NAMES[name]
  const prev = /^da_raw_prev_obs_(\d+)$/.exec(name)
  if (prev) return ORDINAL_BACK[prev[1]] ?? `Measurement ${prev[1]} back`
  const age = /^da_raw_prev_obs_(\d+)_weeks_ago$/.exec(name)
  if (age) return `Weeks since measurement ${age[1]} back`
  // Rolling statistics of the last measured DA over the k weeks before the forecast
  const roll = /^raw_obs_roll_(max|mean|std)_(\d+)$/.exec(name)
  if (roll) return `${ROLLING[roll[1]]} measured DA, last ${roll[2]} weeks`
  return name
}
