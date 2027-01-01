import React from 'react'
import { LEVEL_COLORS } from '../../lib/colors'

/** @param {{ level: 'already' | 'quiet' | 'watch' | 'warning' | 'unavailable', config: import('../../services/contract').Config }} props */
export default function LevelTag({ level, config }) {
  const name = config.levels.find((l) => l.name.toLowerCase() === level)?.name
  let label = name ?? level
  if (level === 'already') label = `Already ≥ ${config.spikeThreshold}`
  else if (level === 'unavailable') label = 'Unavailable'

  const color = LEVEL_COLORS[level === 'already' ? 'Already' : name]
  return (
    <span className="inline-flex items-center gap-1.5">
      {color && <span className="swatch inline-block w-3 h-3 shrink-0 border border-gray-500" style={{ background: color }} />}
      {label}
    </span>
  )
}
