import { useCallback, useEffect, useRef, useState } from 'react'
import ErrorToast from './components/ErrorToast'
import FactorsChart from './components/FactorsChart'
import FlightCard from './components/FlightCard'
import FlightForm from './components/FlightForm'
import ForecastPanel from './components/ForecastPanel'
import GaugeMeter from './components/GaugeMeter'
import { MoonIcon, SunIcon } from './components/Icons'
import RouteMap from './components/RouteMap'
import Shell from './components/Shell'
import { predictDelay } from './utils/api'
import { code } from './utils/flightInfo'

const INITIAL_FORM = {
  airline:             '',
  origin:              '',
  destination:         '',
  scheduled_departure: '',
  tail_number:         '',
}

const routeKey = ({ origin, destination }) => `${code(origin)}-${code(destination)}`

export default function App() {
  const [isDark, setIsDark] = useState(
    () => window.matchMedia('(prefers-color-scheme: dark)').matches
  )
  const [formData, setFormData] = useState(INITIAL_FORM)
  const [result, setResult]     = useState(null)
  const [flight, setFlight]     = useState(null) // what the result on screen was for
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState(null)
  const dialRef = useRef(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark)
  }, [isDark])

  // On small screens the answer appears below the form, so bring it into view
  useEffect(() => {
    if (!result || !dialRef.current) return
    const { top, height } = dialRef.current.getBoundingClientRect()
    if (top + height <= window.innerHeight + 40) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    dialRef.current.scrollIntoView({ behavior: still ? 'auto' : 'smooth', block: 'start' })
  }, [result])

  const handleChange = (e) => {
    const { name, value } = e.target
    setFormData((prev) => ({ ...prev, [name]: value }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const data = await predictDelay(formData)
      setResult(data)
      setFlight(formData)
    } catch (err) {
      const msg =
        err.response?.data?.detail ||
        err.response?.data?.error ||
        err.message ||
        'Prediction failed. Please try again.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  const dismissError = useCallback(() => setError(null), [])

  // Only colour the route while the map still shows the flight that was predicted
  const mapRisk = result && routeKey(formData) === routeKey(flight) ? result.risk_level : null

  return (
    <>
      {error && <ErrorToast message={error} onDismiss={dismissError} />}
      <Shell
        hasResult={Boolean(result)}
        loading={loading}
        header={
          <div className="panel flex items-center justify-between gap-3 py-2.5 pl-4 pr-2">
            <div className="min-w-0">
              <h1 className="text-[21px] font-bold leading-6 tracking-[-0.035em]">Flight Delay Predictor</h1>
              <p className="text-[12.5px] leading-[17px] text-ink-2">
                LightGBM · SHAP Explanations · T-24h Rule
              </p>
            </div>
            <button
              onClick={() => setIsDark(!isDark)}
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-[10px] bg-raised text-ink transition-colors duration-150 hover:bg-ink hover:text-card focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              aria-label="Toggle dark mode"
            >
              {isDark ? <SunIcon /> : <MoonIcon />}
            </button>
          </div>
        }
        map={
          <RouteMap
            origin={formData.origin}
            destination={formData.destination}
            departure={formData.scheduled_departure}
            riskLevel={mapRisk}
            loading={loading}
          />
        }
        flight={<FlightCard flight={result ? flight : formData} />}
        form={<FlightForm formData={formData} onChange={handleChange} onSubmit={handleSubmit} loading={loading} />}
        dial={
          result && (
            <div ref={dialRef} className="h-full scroll-mt-9">
              <GaugeMeter
                probability={result.delay_probability}
                riskLevel={result.risk_level}
                threshold={result.threshold_used}
              />
            </div>
          )
        }
        weather={result && <ForecastPanel forecast={result.forecast} flight={flight} />}
        factors={result && <FactorsChart factors={result.top_factors} />}
        footer={
          <p className="panel px-4 py-2 text-[12px] leading-4 text-ink-2">
            Binary classification · ≥15 min arrival delay · No post-departure data used
          </p>
        }
      />
    </>
  )
}
