import React from 'react'
import LevelTag from '../ui/LevelTag'

/**
 * How many weeks sat at each alert level, and how many of them a sudden rise followed.
 * @param {{ reliability: import('../../services/contract').Reliability,
 *   config: import('../../services/contract').Config }} props
 */
export default function AlertLevelTable({ reliability, config }) {
  return (
    <table className="text-sm tabular-nums mt-2">
      <thead className="text-left text-xs text-gray-500 border-b border-gray-200">
        <tr>
          <th className="py-2 pr-6 font-normal">Alert level</th>
          <th className="pr-6 font-normal">Weeks at this level</th>
          <th className="font-normal">Followed by a sudden rise</th>
        </tr>
      </thead>
      <tbody>
        {config.levels.map(({ name }) => {
          const { weeks, followed } = reliability.levels[name]
          return (
            <tr key={name} className="border-b border-gray-100 last:border-0">
              <td className="py-1.5 pr-6 whitespace-nowrap">
                <LevelTag level={name.toLowerCase()} config={config} />
              </td>
              <td className="pr-6">{weeks}</td>
              <td>{followed}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
