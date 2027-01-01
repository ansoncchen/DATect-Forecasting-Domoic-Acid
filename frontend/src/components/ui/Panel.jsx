import React from 'react'

export default function Panel({ className = '', children }) {
  return <section className={`border border-gray-300 ${className}`}>{children}</section>
}
