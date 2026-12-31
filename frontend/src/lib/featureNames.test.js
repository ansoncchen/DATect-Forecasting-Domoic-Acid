import { describe, it, expect } from 'vitest'
import { featureLabel } from './featureNames'

describe('featureLabel', () => {
  it('names every input the model uses', () => {
    const inputs = ['month', 'sin_day_of_year', 'cos_day_of_year', 'last_observed_da_raw', 'weeks_since_last_spike',
      'raw_obs_roll_mean_4', 'raw_obs_roll_std_4', 'raw_obs_roll_max_4', 'raw_obs_roll_std_8', 'raw_obs_roll_max_8',
      'raw_obs_roll_std_12', 'raw_obs_roll_max_12', 'da_raw_prev_obs_1', 'da_raw_prev_obs_2',
      'da_raw_prev_obs_2_weeks_ago', 'da_raw_prev_obs_3', 'da_raw_prev_obs_3_weeks_ago', 'da_raw_prev_obs_4',
      'da_raw_prev_obs_diff_1_2']
    for (const n of inputs) expect(featureLabel(n), n).not.toBe(n)
  })
  it('puts the numbered inputs in words', () => {
    expect(featureLabel('last_observed_da_raw')).toBe('Last measured DA')
    expect(featureLabel('da_raw_prev_obs_2')).toBe('Measurement before last (2 back)')
    expect(featureLabel('da_raw_prev_obs_3_weeks_ago')).toBe('Weeks since measurement 3 back')
    expect(featureLabel('raw_obs_roll_max_4')).toBe('Highest measured DA, last 4 weeks')
    expect(featureLabel('raw_obs_roll_std_12')).toBe('Swings in measured DA, last 12 weeks')
  })
  it('leaves an unknown name unchanged', () => {
    expect(featureLabel('something_new')).toBe('something_new')
  })
})
