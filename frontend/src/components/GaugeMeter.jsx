import { useEffect, useState } from 'react'
import { riskStyle } from '../utils/risk'
import { clamp } from '../utils/sphere'
import { PLANE_PATH } from './Icons'
import { Tile } from './Pattern'

const CENTER = 150
const RADIUS = 126
const LENGTH = Math.PI * RADIUS

// 0 sits on the left of the arc, 1 on the right
const pointAt = (value, radius) => {
  const angle = Math.PI * (1 - value)
  return [CENTER + radius * Math.cos(angle), CENTER - radius * Math.sin(angle)]
}

const ARC = `M${CENTER - RADIUS} ${CENTER}A${RADIUS} ${RADIUS} 0 0 1 ${CENTER + RADIUS} ${CENTER}`

export default function GaugeMeter({ probability, riskLevel, threshold }) {
  const risk = riskStyle(riskLevel)
  const pct = Math.round(probability * 100)
  // Start at zero, then let the plane fly to its place
  const [flown, setFlown] = useState(0)
  useEffect(() => {
    const frame = requestAnimationFrame(() => setFlown(clamp(probability, 0, 1)))
    return () => cancelAnimationFrame(frame)
  }, [probability])

  const [x1, y1] = pointAt(threshold, RADIUS - 19)
  const [x2, y2] = pointAt(threshold, RADIUS + 19)
  const glide = 'transition-all duration-[1100ms] ease-out motion-reduce:transition-none'

  return (
    <section
      data-feature="dial"
      className={`flex h-full flex-col rounded-2xl p-4 text-night shadow-[0_10px_30px_rgb(0_0_0/0.14)] ${risk.bg}`}
    >
      <div className="flex items-start justify-between">
        <div>
          <p className="text-[13px] font-medium leading-4">Risk Level</p>
          <p className="mt-0.5 text-[34px] font-bold leading-9 tracking-[-0.04em]">{riskLevel}</p>
        </div>
        <Tile name={risk.shape === 'triangle' ? 'peak' : risk.shape} className="h-9 w-9" fill="fill-night" />
      </div>

      <div className="relative mx-auto -mt-3 w-full max-w-[17.5rem]">
        <svg viewBox="0 0 300 168" className="block w-full overflow-visible" aria-hidden="true">
          <path d={ARC} fill="none" strokeWidth="16" className="stroke-night/20" />
          <path
            d={ARC}
            fill="none"
            strokeWidth="16"
            className={`stroke-night ${glide}`}
            strokeDasharray={LENGTH}
            strokeDashoffset={LENGTH * (1 - flown)}
          />
          {/* Decision threshold */}
          <line x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth="9" className={risk.stroke} />
          <line x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth="3.5" className="stroke-night" />
          <g className={glide} style={{ transform: `rotate(${flown * 180}deg)`, transformOrigin: `${CENTER}px ${CENTER}px` }}>
            <circle cx={CENTER - RADIUS} cy={CENTER} r="19" className="fill-night" />
            <path d={PLANE_PATH} className={risk.fill} transform={`translate(${CENTER - RADIUS} ${CENTER}) scale(1.05) translate(-11.5 -12)`} />
          </g>
        </svg>
        <div className="absolute inset-x-0 bottom-0 text-center">
          <span className="block text-[60px] font-bold leading-[0.85] tracking-[-0.06em]">{pct}%</span>
          <span className="mt-2 block text-[13px] font-medium leading-4">Delay Prob.</span>
        </div>
      </div>

      <p className="mt-3 text-[14px] font-medium leading-[18px]">
        {riskLevel === 'High'
          ? 'High chance of a 15+ min arrival delay.'
          : riskLevel === 'Medium'
          ? 'Moderate delay risk. Monitor before departure.'
          : 'Low delay risk based on historical patterns.'}
      </p>

      <dl className="mt-auto grid grid-cols-2 gap-2 pt-3">
        <div className="border-t-2 border-night pt-1.5">
          <dt className="text-[13px] leading-4">Probability</dt>
          <dd className="text-[20px] font-bold leading-6 tracking-[-0.03em]">{(probability * 100).toFixed(1)}%</dd>
        </div>
        <div className="border-t-2 border-night pt-1.5">
          <dt className="flex items-center gap-1.5 text-[13px] leading-4">
            {/* Same mark as on the arc */}
            <span className="h-3 w-[3px] bg-night" />
            Threshold
          </dt>
          <dd className="text-[20px] font-bold leading-6 tracking-[-0.03em]">{(threshold * 100).toFixed(0)}%</dd>
        </div>
      </dl>
    </section>
  )
}
