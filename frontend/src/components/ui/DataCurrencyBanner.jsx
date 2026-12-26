import React from 'react'
import { format } from 'date-fns'
import { Link, useLocation } from 'react-router-dom'
import { useConfig } from '../../context/ConfigContext'
import { dataCurrencyNotice } from '../../lib/risk'

export default function DataCurrencyBanner() {
  const { config } = useConfig()
  const { pathname } = useLocation()
  if (!config || !['/past', '/data'].includes(pathname)) return null
  const notice = dataCurrencyNotice(config.newestMeasurement, format(new Date(), 'yyyy-MM-dd'))
  return notice ? (
    <p className="text-xs text-gray-500">
      {notice} For the coming week, see <Link to="/" className="underline">This week</Link>.
    </p>
  ) : null
}
