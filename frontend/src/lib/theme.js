import { useSyncExternalStore } from 'react'

const KEY = 'datect.theme'
const system = window.matchMedia('(prefers-color-scheme: dark)')
const listeners = new Set()

function stored() {
  try {
    return localStorage.getItem(KEY)
  } catch {
    return null // storage unavailable
  }
}

/** The visitor's choice, or the computer's setting until they make one. */
let theme = stored() ?? (system.matches ? 'dark' : 'light')

function show(next) {
  theme = next
  document.documentElement.dataset.theme = next
  listeners.forEach((f) => f())
}

show(theme)
system.addEventListener('change', (e) => stored() === null && show(e.matches ? 'dark' : 'light'))

export function chooseTheme(next) {
  try {
    localStorage.setItem(KEY, next)
  } catch {
    // storage unavailable
  }
  show(next)
}

/** @returns {'light' | 'dark'} */
export function useTheme() {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f)
      return () => listeners.delete(f)
    },
    () => theme,
  )
}
