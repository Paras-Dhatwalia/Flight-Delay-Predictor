import { riskStyle } from '../utils/risk'

const CENTER = 160
const RADIUS = 124
const TICKS = Array.from({ length: 21 }, (_, i) => i / 20)

// 0 sits on the left of the dial, 1 on the right
const pointAt = (value, radius) => {
  const angle = Math.PI * (1 - value)
  return [CENTER + radius * Math.cos(angle), CENTER - radius * Math.sin(angle)]
}

const arc = (value) =>
  `M${pointAt(0, RADIUS)} A${RADIUS},${RADIUS} 0 0 1 ${pointAt(value, RADIUS)}`

function Tick({ at, from, to, className, width }) {
  const [x1, y1] = pointAt(at, from)
  const [x2, y2] = pointAt(at, to)
  return <line x1={x1} y1={y1} x2={x2} y2={y2} className={className} strokeWidth={width} strokeLinecap="round" />
}

export default function GaugeMeter({ probability, riskLevel, threshold }) {
  const pct = Math.round(probability * 100)

  return (
    <div className="relative mx-auto w-full max-w-[20rem]">
      <svg viewBox="0 0 320 176" className="block w-full" aria-hidden="true">
        {TICKS.map((value, i) => (
          <Tick
            key={value}
            at={value}
            from={RADIUS + 16}
            to={RADIUS + (i % 2 ? 20 : 26)}
            className={i % 2 ? 'stroke-ink/20' : 'stroke-ink/40'}
            width="1.5"
          />
        ))}
        <path d={arc(1)} fill="none" className="stroke-raised" strokeWidth="16" />
        <path
          d={arc(Math.max(probability, 0.001))}
          fill="none"
          stroke="currentColor"
          strokeWidth="16"
          className={riskStyle(riskLevel).text}
        />
        {/* Decision threshold */}
        <Tick at={threshold} from={RADIUS - 14} to={RADIUS + 14} className="stroke-card" width="7" />
        <Tick at={threshold} from={RADIUS - 14} to={RADIUS + 14} className="stroke-ink" width="3" />
      </svg>
      <div className="absolute inset-x-0 bottom-0 text-center">
        <span className="block text-[56px] leading-none tracking-[-0.02em]">{pct}%</span>
        <span className="mt-2 block text-[13px] leading-5 text-ink-2">Delay Prob.</span>
      </div>
    </div>
  )
}
