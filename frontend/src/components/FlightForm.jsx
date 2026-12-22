import { useState, useCallback, useRef } from 'react'
import { predictDelay } from '../utils/api'
import PredictionResult from './PredictionResult'
import LoadingSkeleton from './LoadingSkeleton'
import ErrorToast from './ErrorToast'
import RouteGlobe from './RouteGlobe'
import { PlaneIcon } from './Icons'

const INITIAL_FORM = {
  airline:             '',
  origin:              '',
  destination:         '',
  scheduled_departure: '',
  tail_number:         '',
}

const routeKey = ({ origin, destination }) =>
  `${origin}-${destination}`.toUpperCase().replace(/\s/g, '')

const INPUT_BASE =
  'block w-full rounded-lg border border-ink/15 bg-page px-3 text-ink placeholder:text-ink-3/70 transition-colors duration-150 hover:border-ink/30 focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/40 dark:bg-raised'

const INPUT_SIZE = {
  // Short codes are set large, like on a boarding pass
  code: 'h-14 font-mono text-2xl uppercase',
  text: 'h-12 text-base sm:text-sm',
}

const InputField = ({ label, id, required, size = 'text', className = '', ...props }) => (
  <div className={className}>
    <label htmlFor={id} className="mb-2 block text-[13px] leading-5 text-ink-2">
      {label}{required && <span className="ml-1 text-up">*</span>}
    </label>
    <input id={id} {...props} className={`${INPUT_BASE} ${INPUT_SIZE[size]}`} />
  </div>
)

export default function FlightForm() {
  const [formData, setFormData]   = useState(INITIAL_FORM)
  const [result, setResult]       = useState(null)
  const [flight, setFlight]       = useState(null) // what the result on screen was for
  const [loading, setLoading]     = useState(false)
  const [error, setError]         = useState(null)
  const stageRef = useRef(null)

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

  // Only colour the route while the globe still shows the flight that was predicted
  const mapRisk = result && routeKey(formData) === routeKey(flight) ? result.risk_level : null

  return (
    <div className="flex flex-1 flex-col">
      {error && <ErrorToast message={error} onDismiss={dismissError} />}

      {/* Before a prediction the night sky fills the screen */}
      <div className={`relative bg-band ${loading || result ? '' : 'flex-1'}`}>
        <RouteGlobe
          stageRef={stageRef}
          origin={formData.origin}
          destination={formData.destination}
          departure={formData.scheduled_departure}
          riskLevel={mapRisk}
          loading={loading}
        />
        <div className="relative mx-auto grid max-w-6xl gap-4 px-4 pb-8 pt-20 sm:px-6 lg:grid-cols-[minmax(0,33rem)_minmax(0,1fr)] lg:gap-10 lg:pb-28 lg:pt-28">
          {/* The globe centres the route on this empty area */}
          <div ref={stageRef} className="h-56 sm:h-72 lg:order-last lg:h-[26rem]" />

          {/* Form card */}
          <div className="self-start rounded-2xl bg-card p-5 sm:p-6">
            <h2 className="mb-4 text-base font-bold leading-6">Flight Details</h2>
            <form onSubmit={handleSubmit} noValidate>
              <div className="mb-6 grid grid-cols-2 items-end gap-4 sm:grid-cols-6">
                <InputField
                  label="Airline Code"
                  id="airline"
                  name="airline"
                  value={formData.airline}
                  onChange={handleChange}
                  placeholder="AA"
                  maxLength={3}
                  required
                  size="code"
                  className="col-span-2"
                />
                <InputField
                  label="Origin Airport"
                  id="origin"
                  name="origin"
                  value={formData.origin}
                  onChange={handleChange}
                  placeholder="JFK"
                  maxLength={4}
                  required
                  size="code"
                  className="sm:col-span-2"
                />
                <InputField
                  label="Destination Airport"
                  id="destination"
                  name="destination"
                  value={formData.destination}
                  onChange={handleChange}
                  placeholder="LAX"
                  maxLength={4}
                  required
                  size="code"
                  className="sm:col-span-2"
                />
                <InputField
                  label="Scheduled Departure"
                  type="datetime-local"
                  id="scheduled_departure"
                  name="scheduled_departure"
                  value={formData.scheduled_departure}
                  onChange={handleChange}
                  required
                  className="col-span-2 sm:col-span-3"
                />
                <InputField
                  label="Tail Number (optional)"
                  id="tail_number"
                  name="tail_number"
                  value={formData.tail_number}
                  onChange={handleChange}
                  placeholder="N123AA"
                  className="col-span-2 sm:col-span-3"
                />
              </div>

              <button
                type="submit"
                disabled={loading}
                className="flex h-12 w-full items-center justify-center gap-2 rounded-lg bg-accent px-6 text-[15px] font-bold text-white transition-[background-color,transform] duration-150 ease-out hover:bg-accent-strong active:scale-[0.98] disabled:active:scale-100 disabled:opacity-70 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-card"
              >
                {loading ? (
                  <>
                    <svg className="h-4 w-4 animate-spin motion-reduce:animate-none" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                    Predicting…
                  </>
                ) : (
                  <>
                    Predict Delay
                    <PlaneIcon className="h-4 w-4 rotate-45" />
                  </>
                )}
              </button>
            </form>
          </div>
        </div>
      </div>

      {/* Results */}
      <div className="relative mx-auto w-full max-w-6xl px-4 sm:px-6 lg:-mt-20">
        {loading && <LoadingSkeleton />}
        {!loading && result && <PredictionResult result={result} flight={flight} />}
      </div>
    </div>
  )
}
