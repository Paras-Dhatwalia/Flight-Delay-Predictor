import { FEATURE_LABELS } from '../utils/featureLabels'

const cleanFeatureName = (name) => FEATURE_LABELS[name] || name.replace(/_/g, ' ')

// impact is a change in delay probability: 0.03 = +3 percentage points
const points = (v, digits = 1) =>
  `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(digits)} pts`

// Bars are cut to a point, so they also show which way they push; the tip is the exact value
const POINT = {
  right: 'polygon(0 0, calc(100% - 8px) 0, 100% 50%, calc(100% - 8px) 100%, 0 100%)',
  left: 'polygon(8px 0, 100% 0, 100% 100%, 8px 100%, 0 50%)',
}

function Factor({ feature, impact, zero, scale, order }) {
  const raises = impact >= 0
  const width = `max(9px, ${Math.abs(impact) * scale * 100}%)`
  return (
    <li
      tabIndex={0}
      className="group relative rounded-md focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-4 focus-visible:ring-offset-card"
    >
      <span className="flex justify-between gap-3 text-[14px] leading-[18px]">
        <span className="truncate">{cleanFeatureName(feature)}</span>
        <span className="shrink-0 font-medium tabular-nums">{points(impact)}</span>
      </span>

      {/* Bars start at the zero line: right adds risk, left takes it off */}
      <span className="relative mt-1.5 block h-4 bg-raised">
        <span className="absolute inset-y-0" style={raises ? { left: `${zero * 100}%`, width } : { right: `${(1 - zero) * 100}%`, width }}>
          <span
            className={`block h-full transition-opacity duration-150 group-hover:opacity-80 motion-safe:animate-grow ${
              raises ? 'origin-left bg-up' : 'origin-right bg-down'
            }`}
            style={{ clipPath: raises ? POINT.right : POINT.left, animationDelay: `${300 + order * 80}ms` }}
          />
        </span>
        <span className="absolute -inset-y-[3px] w-0.5 bg-ink" style={{ left: `calc(${zero * 100}% - ${zero * 2}px)` }} />
      </span>

      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-20 mb-1 -translate-x-1/2 whitespace-nowrap rounded-lg bg-ink px-3 py-2 text-xs leading-4 text-card opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100"
      >
        {cleanFeatureName(feature)}
        <span className="block tabular-nums">Impact: {points(impact, 2)}</span>
      </span>
    </li>
  )
}

const LegendItem = ({ color, point, children }) => (
  <span className="flex items-center gap-1.5">
    <span className={`h-3 w-[18px] ${color}`} style={{ clipPath: point }} />
    {children}
  </span>
)

export default function FactorsChart({ factors }) {
  if (!factors || factors.length === 0) {
    return (
      <section data-feature="factors" className="panel flex h-full items-center justify-center p-4">
        <p className="text-center text-sm text-ink-2">No SHAP factors available.</p>
      </section>
    )
  }

  // The zero line moves so that both directions share one scale and no width is wasted
  const most = Math.max(0, ...factors.map((f) => f.impact))
  const least = Math.max(0, ...factors.map((f) => -f.impact))
  const span = most + least || 1

  return (
    <section data-feature="factors" className="panel flex h-full flex-col p-4">
      <h3 className="text-[19px] font-medium leading-6 tracking-[-0.03em]">Key Factors</h3>
      <p className="mt-0.5 text-[13px] leading-[17px] text-ink-2">
        Percentage points added to or taken off the average delay chance
      </p>
      <ul className="my-4 flex flex-1 flex-col justify-between gap-3">
        {factors.map((f, i) => (
          <Factor key={f.feature} {...f} zero={least / span} scale={1 / span} order={i} />
        ))}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] leading-4 text-ink-2">
        <LegendItem color="bg-up" point={POINT.right}>Increases delay risk</LegendItem>
        <LegendItem color="bg-down" point={POINT.left}>Decreases delay risk</LegendItem>
      </div>
    </section>
  )
}
