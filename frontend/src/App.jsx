import { useState, useEffect } from 'react'
import FlightForm from './components/FlightForm'
import { MoonIcon, PlaneIcon, SunIcon } from './components/Icons'

export default function App() {
  const [isDark, setIsDark] = useState(
    () => window.matchMedia('(prefers-color-scheme: dark)').matches
  )

  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
  }, [isDark])

  return (
    <div className="relative flex min-h-screen flex-col">
      {/* Header */}
      <header className="absolute inset-x-0 top-0 z-10 text-band-ink">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 pt-4 sm:px-6 sm:pt-6">
          <div className="flex items-center gap-3">
            <PlaneIcon className="h-6 w-6 shrink-0 rotate-45" />
            <div>
              <h1 className="text-lg font-bold leading-6">Flight Delay Predictor</h1>
              <p className="text-xs leading-4 text-band-ink/70">
                LightGBM · SHAP Explanations · T-24h Rule
              </p>
            </div>
          </div>
          <button
            onClick={() => setIsDark(!isDark)}
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg text-band-ink/80 transition-colors duration-150 hover:bg-band-ink/15 hover:text-band-ink active:bg-band-ink/25 focus:outline-none focus-visible:ring-2 focus-visible:ring-band-ink"
            aria-label="Toggle dark mode"
          >
            {isDark ? <SunIcon /> : <MoonIcon />}
          </button>
        </div>
      </header>

      {/* Main */}
      <main className="flex flex-1 flex-col">
        <FlightForm />
      </main>

      {/* Footer */}
      <footer className="px-4 pb-8 pt-4 text-center text-xs leading-5 text-ink-3">
        Binary classification · ≥15 min arrival delay · No post-departure data used
      </footer>
    </div>
  )
}
