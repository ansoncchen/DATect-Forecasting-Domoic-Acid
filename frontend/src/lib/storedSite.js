const KEY = 'datect.site'

/** The beach last chosen in this browser, or null. */
export function storedSite(sites) {
  try {
    const site = localStorage.getItem(KEY)
    return sites.includes(site) ? site : null
  } catch {
    return null // storage unavailable
  }
}

export function storeSite(site) {
  try {
    localStorage.setItem(KEY, site)
  } catch {
    // storage unavailable
  }
}
