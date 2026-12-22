import { useEffect, useState } from 'react'
import { riskStyle } from '../utils/risk'

const CENTER = 160
const RADIUS = 146
const MARKS = 60

// 0 sits on the left of the dial, 1 on the right
const pointAt = (value, radius) => {
  const angle = Math.PI * (1 - value)
  return [CENTER + radius * Math.cos(angle), CENTER - radius * Math.sin(angle)]
}

function Mark({ at, from, to, ...props }) {
  const [x1, y1] = pointAt(at, from)
  const [x2, y2] = pointAt(at, to)
  return <line x1={x1} y1={y1} x2={x2} y2={y2} strokeLinecap="round" {...props} />
}

export default function GaugeMeter({ probability, riskLevel, threshold }) {
  const pct = Math.round(probability * 100)
  // Start empty, then let the marks light up one after another
  const [lit, setLit] = useState(false)
  useEffect(() => {
    const frame = requestAnimationFrame(() => setLit(true))
    return () => cancelAnimationFrame(frame)
  }, [])

  return (
    <div className="relative mx-auto w-full max-w-[22rem]">
      <svg viewBox="0 0 320 172" className={`block w-full ${riskStyle(riskLevel).text}`} aria-hidden="true">
        {Array.from({ length: MARKS }, (_, i) => {
          const at = (i + 0.5) / MARKS
          return (
            <Mark
              key={i}
              at={at}
              from={RADIUS - 26}
              to={RADIUS}
              strokeWidth="4"
              className={`transition-colors duration-150 ${lit && at <= probability ? 'stroke-current' : 'stroke-raised'}`}
              style={{ transitionDelay: `${i * 12}ms` }}
            />
          )
        })}
        {/* Decision threshold */}
        <Mark at={threshold} from={RADIUS - 34} to={RADIUS + 8} className="stroke-card" strokeWidth="9" />
        <Mark at={threshold} from={RADIUS - 34} to={RADIUS + 8} className="stroke-ink" strokeWidth="3" />
      </svg>
      <div className="absolute inset-x-0 bottom-0 text-center">
        <span className="block text-[64px] leading-none tracking-[-0.03em]">{pct}%</span>
        <span className="mt-2 block text-[13px] leading-5 text-ink-2">Delay Prob.</span>
      </div>
    </div>
  )
}
