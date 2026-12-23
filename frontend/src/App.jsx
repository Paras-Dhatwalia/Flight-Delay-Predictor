import { useEffect, useRef, useState } from 'react'
import AllFactors from './components/AllFactors'
import DepartureTimes from './components/DepartureTimes'
import ErrorToast from './components/ErrorToast'
import FactorsChart from './components/FactorsChart'
import FlightCard from './components/FlightCard'
import FlightForm from './components/FlightForm'
import ForecastPanel from './components/ForecastPanel'
import GaugeMeter from './components/GaugeMeter'
import HowItWorks from './components/HowItWorks'
import { MoonIcon, SunIcon } from './components/Icons'
import RouteMap from './components/RouteMap'
import Shell from './components/Shell'
import StaleNotice from './components/StaleNotice'
import { explainError, predictDelay } from './utils/api'
import { checkFlight, recognised, sameFlight } from './utils/flightCheck'
import { code } from './utils/flightInfo'

const INITIAL_FORM = {
  airline:             '',
  origin:              '',
  destination:         '',
  scheduled_departure: '',
  tail_number:         '',
}

const routeKey = ({ origin, destination }) => `${code(origin)}-${code(destination)}`

const focusField = (name) => document.getElementById(name)?.focus()

export default function App() {
  const [isDark, setIsDark] = useState(
    () => window.matchMedia('(prefers-color-scheme: dark)').matches
  )
  const [formData, setFormData] = useState(INITIAL_FORM)
  const [answer, setAnswer]     = useState(null) // { result, flight }: the flight it was for
  const [loading, setLoading]   = useState(false)
  const [problems, setProblems] = useState({}) // by field
  const [error, setError]       = useState(null) // { message, flight }: what to try again
  const [detail, setDetail]     = useState(null) // 'times', 'factors' or nothing opened
  const request = useRef(null)
  const refused = useRef(null) // the field the API refused

  const { result, flight } = answer ?? {}
  const stale = Boolean(answer) && !loading && !sameFlight(formData, flight)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark)
  }, [isDark])

  // On small screens the form moves once loading ends, and moving it would lose the focus
  useEffect(() => {
    if (loading || !refused.current) return
    focusField(refused.current)
    refused.current = null
  }, [loading])

  const change = (changes) => {
    const left = checkFlight({ ...formData, ...changes })
    setFormData((prev) => ({ ...prev, ...changes }))
    // A corrected field loses its message; the others keep theirs until they are right
    setProblems(Object.fromEntries(Object.entries(left).filter(([name]) => problems[name] && !(name in changes))))
    setDetail(null)
  }

  const predict = async (wanted) => {
    const found = checkFlight(wanted)
    setFormData(wanted)
    setProblems(found)
    setError(null)
    setDetail(null)
    if (Object.keys(found).length) return focusField(Object.keys(found)[0])

    request.current?.abort()
    const current = new AbortController()
    request.current = current
    setLoading(true)
    try {
      const data = await predictDelay(wanted, current.signal)
      if (!current.signal.aborted) setAnswer({ result: data, flight: wanted })
    } catch (err) {
      if (current.signal.aborted) return
      const { message, field } = explainError(err)
      if (field in INITIAL_FORM) {
        setProblems({ [field]: message })
        refused.current = field
      } else {
        setError({ message, flight: wanted })
      }
    } finally {
      if (request.current === current) setLoading(false)
    }
  }

  const shown = recognised(formData)

  // Only colour the route while the map still shows the flight that was predicted
  const mapRisk = answer && !loading && routeKey(formData) === routeKey(flight) ? result.risk_level : null

  return (
    <>
      {error && <ErrorToast message={error.message} onRetry={() => predict(error.flight)} onDismiss={() => setError(null)} />}
      <p role="status" className="sr-only">
        {loading
          ? 'Predicting…'
          : answer && `${result.risk_level} risk: ${Math.round(result.delay_probability * 100)}% chance that ${code(flight.airline)} ${code(flight.origin)} to ${code(flight.destination)} arrives 15 or more minutes late.`}
      </p>
      <Shell
        hasResult={Boolean(answer)}
        loading={loading}
        stale={stale}
        header={
          <div className="panel flex items-center justify-between gap-3 py-3 pl-4 pr-2.5">
            <div className="min-w-0">
              <h1 className="text-[clamp(23px,7.2vw,31px)] font-medium leading-[1.05] tracking-[-0.055em]">Flight Delay Predictor</h1>
              <p className="mt-1 text-[12.5px] leading-[17px] text-ink-2">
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
            origin={shown.origin}
            destination={shown.destination}
            departure={formData.scheduled_departure}
            riskLevel={mapRisk}
            loading={loading}
          />
        }
        flight={
          <FlightCard
            flight={answer && !loading ? flight : shown}
            compact={Boolean(answer) || loading}
            onEdit={answer && !loading ? () => focusField('airline') : undefined}
          />
        }
        form={
          <FlightForm
            formData={formData}
            problems={problems}
            onChange={(name, value) => change({ [name]: value })}
            onSwap={() => change({ origin: formData.destination, destination: formData.origin })}
            onSubmit={(e) => {
              e.preventDefault()
              predict(formData)
            }}
            loading={loading}
          />
        }
        notice={stale && <StaleNotice flight={flight} onPredict={() => predict(formData)} onUndo={() => change(flight)} />}
        dial={answer && <GaugeMeter result={result} flight={flight} onCompare={() => setDetail('times')} />}
        weather={answer && <ForecastPanel result={result} flight={flight} onRetry={() => predict(flight)} />}
        factors={answer && <FactorsChart result={result} flight={flight} onShowAll={() => setDetail('factors')} />}
        times={
          detail === 'times' && (
            <DepartureTimes
              result={result}
              flight={flight}
              onUse={(time) => predict({ ...flight, scheduled_departure: `${flight.scheduled_departure.slice(0, 11)}${time}` })}
              onRefresh={() => predict(flight)}
              onClose={() => setDetail(null)}
            />
          )
        }
        allFactors={detail === 'factors' && <AllFactors result={result} flight={flight} onClose={() => setDetail(null)} />}
        footer={<HowItWorks result={result} flight={flight} />}
      />
    </>
  )
}
