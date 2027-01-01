import React from 'react'

const ROWS = [
  ['ensemble', 'DATect model'],
  ['naive', 'Repeat the last measurement'],
  ['linear', 'Simple linear model (ridge)'],
]

/**
 * @param {{ models: import('../../services/contract').Reliability['models'] }} props
 */
export default function ModelComparison({ models }) {
  return (
    <table className="data-table mt-2">
      <thead>
        <tr>
          <th scope="col">Method</th>
          <th scope="col">Typical error (µg/g)</th>
          <th scope="col">R² (higher is better)</th>
        </tr>
      </thead>
      <tbody>
        {ROWS.map(([key, label]) => {
          const m = models?.[key]
          return (
            <tr key={key}>
              <td>{label}</td>
              {m && m.r2 != null && m.mae != null ? (
                <>
                  <td className="num">{m.mae.toFixed(1)}</td>
                  <td className="num">{m.r2.toFixed(2)}</td>
                </>
              ) : (
                <td colSpan={2} className="text-gray-500">too few</td>
              )}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}
