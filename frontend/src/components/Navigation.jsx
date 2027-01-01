import React from 'react'
import { NavLink } from 'react-router-dom'

const NAV_ITEMS = [
  { path: '/', label: 'This week' },
  { path: '/past', label: 'Past weeks' },
  { path: '/track-record', label: 'Track record' },
  { path: '/data', label: 'Data explorer' },
  { path: '/about', label: 'About' },
]

const Navigation = () => {
  return (
    <nav className="border-b border-gray-400" style={{ background: '#c4c4c4' }}>
      <div className="max-w-[82rem] mx-auto px-3 py-1.5 flex flex-wrap items-center gap-1">
        <span className="font-bold mr-2">DATect</span>
        {NAV_ITEMS.map(({ path, label }) => (
          <NavLink key={path} to={path} end className="btn px-2 sm:px-3">{label}</NavLink>
        ))}
      </div>
    </nav>
  )
}

export default Navigation
