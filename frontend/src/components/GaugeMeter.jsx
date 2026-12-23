import { useEffect, useState } from 'react'
import { airlineShort, code } from '../utils/flightInfo'
import { riskStyle } from '../utils/risk'
import { clamp } from '../utils/sphere'

const CENTER = 160
const RADIUS = 136
const BASE = 152
const REVEAL = { delay: 200, duration: 1100 }

// 0 sits on the left of the dial, 1 on the right
const pointAt = (value, radius) => {
  const angle = Math.PI * (1 - value)
  return [CENTER + radius * Math.cos(angle), BASE - radius * Math.sin(angle)]
}

const ARC = `M${CENTER - RADIUS} ${BASE}A${RADIUS} ${RADIUS} 0 0 1 ${CENTER + RADIUS} ${BASE}`

const prefersStill = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches
const easeBoth = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2)

// Runs from 0 to 1 once, so the dial and the number count up together
function useReveal() {
  const [share, setShare] = useState(() => (prefersStill() ? 1 : 0))
  useEffect(() => {
    if (prefersStill()) return
    const start = performance.now() + REVEAL.delay
    let frame
    const step = (now) => {
      const t = clamp((now - start) / REVEAL.duration, 0, 1)
      setShare(easeBoth(t))
      if (t < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [])
  return share
}

function Threshold({ at, ...props }) {
  const [x1, y1] = pointAt(at, RADIUS - 22)
  const [x2, y2] = pointAt(at, RADIUS + 22)
  return <line x1={x1} y1={y1} x2={x2} y2={y2} {...props} />
}

const Fact = ({ figure, mark, children }) => (
  <li className="flex items-baseline gap-2.5 py-2 text-[13px] leading-[17px] xl:short:py-1.5">
    <span className="flex w-12 shrink-0 items-baseline gap-1.5 text-[17px] font-medium tracking-[-0.03em]">
      {mark && <span className="h-3.5 w-[3px] self-center bg-night" />}
      {figure}
    </span>
    <span className="min-w-0">{children}</span>
  </li>
)

const percent = (v) => `${Math.round(v * 100)}%`

// The whole percent that a label covers, from the two cuts the API used
const RANGES = {
  Low: ({ threshold_used: cut }) => `under ${percent(cut)}`,
  Medium: ({ threshold_used: cut, high_threshold: high }) => `${percent(cut)} to ${percent(high)}`,
  High: ({ high_threshold: high }) => `${percent(high)} and up`,
}

function recordOf({ level, flights }, flight) {
  const [from, to] = [code(flight.origin), code(flight.destination)]
  const count = flights.toLocaleString('en-US')
  if (level === 'airline_route') return `of ${count} ${airlineShort(flight.airline)} flights from ${from} to ${to} were late in 2024`
  if (level === 'route') return `of ${count} flights from ${from} to ${to}, all airlines, were late in 2024`
  return `of ${count} flights leaving ${from}, all routes, were late in 2024`
}

// One, two or three steps filled, so the order of the levels doesn't rest on colour
const Steps = ({ step, className }) => (
  <span className={`flex items-end gap-1 ${className}`} aria-hidden="true">
    {[1, 2, 3].map((n) => (
      <span key={n} className={`flex-1 rounded-tr-full ${n <= step ? 'bg-night' : 'bg-night/15'}`} style={{ height: `${n * 33.3}%` }} />
    ))}
  </span>
)

export default function GaugeMeter({ result, flight, onCompare }) {
  const { delay_probability: probability, risk_level: riskLevel, threshold_used: threshold, past_record: record } = result
  const reveal = useReveal()
  const { bg, step } = riskStyle(riskLevel)
  const now = clamp(probability, 0, 1) * reveal
  const [x, y] = pointAt(now, RADIUS)

  return (
    <section
      data-feature="dial"
      className={`flex h-full flex-col justify-between gap-3 rounded-2xl p-4 xl:short:gap-2 xl:short:p-3.5 text-night shadow-[0_10px_30px_rgb(0_0_0/0.14)] ${bg}`}
    >
      <div className="relative mx-auto w-full max-w-[21rem] xl:short:max-w-[13.5rem]">
        <svg viewBox="0 0 320 172" className="block w-full" fill="none" aria-hidden="true">
          <path d={ARC} className="stroke-night/15" strokeWidth="28" />
          <path d={ARC} className="stroke-night" strokeWidth="28" pathLength="100" strokeDasharray={`${now * 100} 200`} />
          <circle cx={x} cy={y} r="16" className="fill-white stroke-night" strokeWidth="6" />
          {/* Decision threshold, on top so it still shows when the answer is close to it */}
          <Threshold at={threshold} className="stroke-white" strokeWidth="9" />
          <Threshold at={threshold} className="stroke-night" strokeWidth="3" />
        </svg>
        <div className="absolute inset-x-0 bottom-0 text-center">
          <span className={`block font-medium leading-[0.9] tracking-[-0.06em] ${probability >= 0.995 ? 'text-[60px] xl:text-[52px] roomy:text-[60px] xl:short:text-[44px]' : 'text-[72px] xl:text-[62px] roomy:text-[72px] xl:short:text-[52px]'}`} aria-hidden="true">
            {Math.round(now * 100)}%
          </span>
          <span className="sr-only">{Math.round(probability * 100)}%</span>
          <span className="mt-1 block text-[13px] leading-4">Delay Prob.</span>
        </div>
      </div>

      <div>
        <p className="text-[13px] leading-4">Risk Level</p>
        <div className="flex items-end justify-between gap-3">
          <p className={`font-medium leading-[1.02] tracking-[-0.055em] ${riskLevel === 'Medium' ? 'text-[56px] xl:text-[46px] roomy:text-[52px]' : 'text-[64px] xl:text-[56px] roomy:text-[64px]'}`}>
            {riskLevel}
          </p>
          <Steps step={step} className="mb-2 h-12 w-[4.5rem] shrink-0" />
        </div>
        <p className="mt-1 text-[14px] leading-[18px]">
          {riskLevel === 'High'
            ? 'High chance of a 15+ min arrival delay.'
            : riskLevel === 'Medium'
            ? 'Moderate delay risk. Monitor before departure.'
            : result.model_used === 'weather'
            ? 'Low delay risk based on the forecast and historical patterns.'
            : 'Low delay risk based on historical patterns.'}
        </p>
      </div>

      <ul className="divide-y divide-night/20 border-t border-night/20">
        <Fact figure={percent(result.late_rate_for_risk)}>
          of {riskLevel} flights ({RANGES[riskLevel](result)}) were late in 2024 tests
        </Fact>
        {record && (
          <Fact figure={percent(record.late_rate)}>
            {recordOf(record, flight)}
            {!result.route_seen && '. This route had no flights in the 2024 data'}
          </Fact>
        )}
        <Fact figure={percent(threshold)} mark>
          Threshold: Medium starts here
          {riskLevel === 'Low' && percent(probability) === percent(threshold) && '. This flight is just under it'}
        </Fact>
      </ul>

      <button
        type="button"
        onClick={onCompare}
        className="min-h-[2.75rem] rounded-[10px] bg-night px-4 text-[15px] font-medium text-white transition-transform duration-150 ease-out active:scale-[0.98] focus:outline-none focus-visible:ring-2 focus-visible:ring-night focus-visible:ring-offset-2"
      >
        Compare departure times
      </button>
    </section>
  )
}
