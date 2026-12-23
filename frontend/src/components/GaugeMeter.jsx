import { useEffect, useState } from 'react'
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

const Figure = ({ label, mark, children }) => (
  <div className="rounded-[10px] bg-night/10 px-3 py-2">
    <dt className="flex items-center gap-2 text-[13px] leading-4">
      {mark && <span className="h-3.5 w-[3px] bg-night" />}
      {label}
    </dt>
    <dd className="mt-0.5 text-lg font-medium leading-6 tracking-[-0.02em]">{children}</dd>
  </div>
)

// One, two or three steps filled, so the order of the levels doesn't rest on colour
const Steps = ({ step, className }) => (
  <span className={`flex items-end gap-1 ${className}`} aria-hidden="true">
    {[1, 2, 3].map((n) => (
      <span key={n} className={`flex-1 rounded-tr-full ${n <= step ? 'bg-night' : 'bg-night/15'}`} style={{ height: `${n * 33.3}%` }} />
    ))}
  </span>
)

export default function GaugeMeter({ probability, riskLevel, threshold }) {
  const reveal = useReveal()
  const { bg, step } = riskStyle(riskLevel)
  const now = clamp(probability, 0, 1) * reveal
  const [x, y] = pointAt(now, RADIUS)

  return (
    <section
      data-feature="dial"
      className={`flex h-full flex-col justify-between gap-3 rounded-2xl p-4 text-night shadow-[0_10px_30px_rgb(0_0_0/0.14)] ${bg}`}
    >
      <div className="relative mx-auto w-full max-w-[21rem]">
        <svg viewBox="0 0 320 172" className="block w-full" fill="none" aria-hidden="true">
          <path d={ARC} className="stroke-night/15" strokeWidth="28" />
          <path d={ARC} className="stroke-night" strokeWidth="28" pathLength="100" strokeDasharray={`${now * 100} 200`} />
          <circle cx={x} cy={y} r="16" className="fill-white stroke-night" strokeWidth="6" />
          {/* Decision threshold, on top so it still shows when the answer is close to it */}
          <Threshold at={threshold} className="stroke-white" strokeWidth="9" />
          <Threshold at={threshold} className="stroke-night" strokeWidth="3" />
        </svg>
        <div className="absolute inset-x-0 bottom-0 text-center">
          <span className={`block font-medium leading-[0.9] tracking-[-0.06em] ${probability >= 0.995 ? 'text-[60px] xl:text-[52px] roomy:text-[60px]' : 'text-[72px] xl:text-[62px] roomy:text-[72px]'}`} aria-hidden="true">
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
            : 'Low delay risk based on historical patterns.'}
        </p>
      </div>

      <dl className="grid grid-cols-2 gap-1.5">
        <Figure label="Probability">{(probability * 100).toFixed(1)}%</Figure>
        <Figure label="Threshold" mark>{(threshold * 100).toFixed(0)}%</Figure>
      </dl>
    </section>
  )
}
