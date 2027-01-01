import React from 'react'
import LevelTag from '../ui/LevelTag'

/**
 * How many weeks sat at each alert level, and how many of them a sudden rise followed.
 * @param {{ reliability: import('../../services/contract').Reliability,
 *   config: import('../../services/contract').Config }} props
 */
export default function AlertLevelTable({ reliability, config }) {
  return (
    <table className="data-table mt-2">
      <thead>
        <tr>
          <th scope="col">Alert level</th>
          <th scope="col">Weeks at this level</th>
          <th scope="col">Followed by a sudden rise</th>
        </tr>
      </thead>
      <tbody>
        {config.levels.map(({ name }) => {
          const { weeks, followed } = reliability.levels[name]
          return (
            <tr key={name}>
              <td>
                <LevelTag level={name.toLowerCase()} config={config} />
              </td>
              <td className="num">{weeks}</td>
              <td className="num">{followed}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
