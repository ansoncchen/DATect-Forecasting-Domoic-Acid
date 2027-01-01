import React from 'react'

/**
 * One row per beach, north to south; selecting one is the caller's business. The name is a real
 * button, so the row works by keyboard and for screen readers; the rest of the row is a mouse target.
 * @param {{ sites: string[], selected: string, onSelect: (site: string) => void,
 *   heads: [label: string, className?: string][], cells: (site: string) => React.ReactNode,
 *   tag?: (site: string) => React.ReactNode, name?: string }} props `cells` returns the row's <td>s;
 *   `name` heads the first column
 */
export default function SiteTable({ sites, selected, onSelect, heads, cells, tag, name = 'Site' }) {
  return (
    <div className="overflow-x-auto">
      <table className="data-table w-full">
        <thead>
          <tr>
            <th scope="col">{name}</th>
            {heads.map(([label, className]) => <th key={label} scope="col" className={className}>{label}</th>)}
          </tr>
        </thead>
        <tbody>
          {sites.map((site) => (
            <tr
              key={site}
              onClick={() => onSelect(site)}
              className={`cursor-pointer ${site === selected ? 'selected' : 'hover:bg-gray-100'}`}
            >
              <th scope="row" className="font-normal">
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    onSelect(site)
                  }}
                  aria-current={site === selected ? 'true' : undefined}
                  className="text-left"
                >
                  {site}
                </button>
                {tag?.(site)}
              </th>
              {cells(site)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
