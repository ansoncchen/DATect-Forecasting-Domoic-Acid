import { formatPct, formatScore, formatValue, ratioWords } from './format'
import { levelKey } from './risk'

/**
 * A short warning for a site whose range missed often, in plain words.
 * @param {string} site
 * @param {import('../services/contract').Reliability} reliability
 * @param {string} holdoutLabel
 * @returns {string}
 */
export function weakSiteText(site, reliability, holdoutLabel) {
  const { inside, nBanded } = reliability.band
  return `Less reliable at ${site}: in ${holdoutLabel} only ${inside} of ${nBanded} measurements landed inside the likely range.`
}

/** What the two shades of a range mean. The inner one misses as often as it holds, so say so. */
export function rangeShadesText(bandLevel) {
  return `Inner band: half of results land inside it, half outside. Outer band: about ${Math.round(bandLevel * 10)} in 10 land inside.`
}

/**
 * What the alert level means, in plain words. The level is the API's call.
 * @param {'already' | 'quiet' | 'watch' | 'warning' | 'unavailable'} level
 * @param {number} threshold
 * @returns {string}
 */
export function alertPlain(level, threshold) {
  const rise = `A sudden rise to ${threshold} µg/g or more`
  switch (level) {
    case 'quiet':
      return `${rise} looks unlikely.`
    case 'watch':
      return `${rise} is possible.`
    case 'warning':
      return `${rise} is more likely than usual.`
    case 'already':
      return `The last measurement was already at or above ${threshold} µg/g, so this alert does not apply; follow the forecast and the measurements.`
    default:
      return 'No rise alert is available for this week.'
  }
}

/**
 * How often weeks at an alert level were followed by a rise, in plain words.
 * @param {string} levelName
 * @param {{ weeks: number, followed: number }} record
 * @param {string} holdoutLabel
 * @param {number} threshold
 * @returns {string}
 */
export function levelRecordPlain(levelName, { weeks, followed }, holdoutLabel, threshold) {
  const rise = `a rise to ${threshold} µg/g or more`
  if (followed === 0) return `In ${holdoutLabel}, none of the ${weeks} ${levelName} weeks was followed by ${rise}.`
  return `In ${holdoutLabel}, ${followed} of ${weeks} ${levelName} weeks (${ratioWords(followed, weeks)}) were followed by ${rise}.`
}

/**
 * All-sites record of the alert on jumps to 20 or more.
 * @param {import('../services/contract').Reliability} overall
 * @param {string} holdoutLabel
 * @returns {string}
 */
export function trackRecordText(overall, holdoutLabel) {
  const { onsets, alarms } = overall
  const falseAlarms = alarms.n - alarms.followed
  return `${holdoutLabel}, all sites: caught ${onsets.caught} of ${onsets.n} jumps (${ratioWords(onsets.caught, onsets.n)}); ${alarms.followed} of ${alarms.n} alarms were followed by one (${ratioWords(alarms.followed, alarms.n)}). ${alarms.falseNearMiss} of the ${falseAlarms} false alarms were near misses at 10–20 µg/g.`
}

/**
 * One site's jumps caught and alarms followed.
 * @param {string} site
 * @param {{ n: number, caught: number, quietAlarmed: number }} onsets
 * @returns {string}
 */
export function siteRecordText(site, onsets) {
  const alarms = onsets.caught + onsets.quietAlarmed
  const jumps = onsets.n ? `${onsets.caught} of ${onsets.n} jumps caught` : 'no jumps to ≥ 20'
  const followed = alarms ? `${onsets.caught} of ${alarms} alarms followed by one` : 'no alarms'
  return `${site}: ${jumps}; ${followed}.`
}

/**
 * How the likely range did at sudden rises, where it holds far less often than overall. Pass the
 * all-sites record: one site has too few rises to show it.
 * @param {import('../services/contract').Reliability} overall
 * @returns {string}
 */
export function rangeAtRisesText({ band, onsets }) {
  return `The likely range describes typical weeks, not jumps: across all sites it held at ${band.onsetsInside} of ${onsets.n} sudden rises. The rise alert is there for those.`
}

/**
 * How the live forecasts have done against repeating the last result, in plain words.
 * @param {ReturnType<import('../services/contract').toLive>['score']} score
 * @param {number} threshold
 * @returns {string[]} one sentence per entry
 */
export function liveScoreText(score, threshold) {
  if (score.n === 0) {
    return ['No lab result has come in yet for a week these forecasts covered. Beaches are sampled about every two weeks.']
  }
  const lines = [
    `Over ${score.n} lab result${score.n === 1 ? '' : 's'}, the forecast was off by ${formatValue(score.mae)} µg/g on average. Repeating the last result would have been off by ${formatValue(score.maeLastValue)}.`,
  ]
  lines.push(score.rises
    ? `The alert caught ${score.risesCaught} of ${score.rises} sudden rises to ${threshold} µg/g or more.`
    : `No sudden rise to ${threshold} µg/g or more so far.`)
  if (score.alarms) lines.push(`${score.alarmsFollowed} of its ${score.alarms} alarms were followed by one.`)
  if (score.n < 30) lines.push('That is too few results to judge it by.')
  return lines
}

/**
 * How often the alert went off for nothing in the test years.
 * @param {import('../services/contract').Reliability} overall
 * @param {string} holdoutLabel
 * @returns {string}
 */
export function falseAlarmText({ onsets }, holdoutLabel) {
  return `The alert gives many false alarms: in ${holdoutLabel} it caught ${onsets.caught} of ${onsets.n} sudden rises, but also went off in ${onsets.quietAlarmed} of ${onsets.quiet} weeks without one.`
}

const COUNT_WORDS = ['one', 'two', 'three', 'four', 'five']

/**
 * The last few measurements, in words a reader cannot take for newest first.
 * @param {number[]} values oldest first, at most five
 * @returns {string}
 */
export function recentValuesText(values) {
  const list = `${values.map((v) => formatValue(v)).join(', ')} µg/g`
  return values.length === 1 ? `Last one: ${list}` : `Last ${COUNT_WORDS[values.length - 1]}, oldest to newest: ${list}`
}

/**
 * @param {number} threshold
 * @returns {string}
 */
export function jumpDefinition(threshold) {
  return `A sudden rise (or jump): the last value known when the forecast was made was below ${threshold} µg/g and the measurement reached ${threshold} or more.`
}

/**
 * What the classifier score is.
 * @param {number} threshold
 * @returns {string}
 */
export function scoreCaption(threshold) {
  return `classifier score for ${threshold} µg/g or more that week. Not a calibrated chance.`
}

/**
 * The classifier score each level starts from, for the levels that have a cutoff.
 * @param {{ name: string, cutoff: number | null }[]} levels
 * @returns {string}
 */
export function levelCutoffsText(levels) {
  return levels
    .filter((l) => l.cutoff != null)
    .map((l) => `${l.name} from ${formatScore(l.cutoff)}`)
    .join(', ')
}

/**
 * The classifier's alert condition. Whether it holds is the API's call; when two decimals
 * read equal the wording keeps that call instead of printing "0.10 < 0.10".
 * @param {number | null} score
 * @param {number} cutoff
 * @param {boolean} holds
 * @returns {string}
 */
export function classifierConditionText(score, cutoff, holds) {
  if (score == null) return 'Classifier score unavailable'
  const [s, c] = [formatScore(score), formatScore(cutoff)]
  if (holds) return `Classifier score ${s} ≥ ${c}`
  return s === c ? `Classifier score just under ${c}` : `Classifier score ${s} < ${c}`
}

/**
 * The forecast's alert condition, worded like the classifier's: never "12.0 < 12".
 * @param {number} value
 * @param {number} cutoff
 * @param {boolean} holds
 * @returns {string}
 */
export function forecastConditionText(value, cutoff, holds) {
  const v = formatValue(value)
  if (holds) return `Forecast ${v} ≥ ${cutoff} µg/g`
  return v === formatValue(cutoff) ? `Forecast just under ${cutoff} µg/g` : `Forecast ${v} < ${cutoff} µg/g`
}

/**
 * Why the range's chance of the threshold or more differs from the alert's classifier score.
 * @param {{ bandPExceed: number, alert: { probability: number | null, reason: string | null } }} forecast
 * @param {number} threshold
 * @returns {string}
 */
export function bandVsAlertText(forecast, threshold) {
  const { bandPExceed, alert } = forecast
  const range = `Not the alert. The range puts ≥ ${threshold} at ${formatPct(bandPExceed)}`
  if (levelKey(alert) === 'already') {
    return `${range}; the alert does not apply, because the last measurement is already at or above ${threshold}.`
  }
  if (alert.probability == null) return `${range}; the alert's classifier score is unavailable for this week.`
  return `${range}; the alert's classifier score is ${formatScore(alert.probability)}, which is not a calibrated chance. The alert keeps the classifier because the range was not shown to catch jumps as well.`
}
