import { describeFactor, points, strongest } from '../utils/factors'
import { FEATURE_LABELS } from '../utils/featureLabels'

const cleanFeatureName = (name) => FEATURE_LABELS[name] || name.replace(/_/g, ' ')

// Bars are cut to a point, so they also show which way they push; the tip is the exact value
const POINT = {
  right: 'polygon(0 0, calc(100% - 8px) 0, 100% 50%, calc(100% - 8px) 100%, 0 100%)',
  left: 'polygon(8px 0, 100% 0, 100% 100%, 8px 100%, 0 50%)',
}

// Starts at the zero line: right adds risk, left takes it off
export function ImpactBar({ impact, zero, scale, order = 0, muted }) {
  const raises = impact >= 0
  const width = `max(9px, ${Math.abs(impact) * scale * 100}%)`
  return (
    <span className="relative block h-3.5 bg-raised">
      <span className="absolute inset-y-0" style={raises ? { left: `${zero * 100}%`, width } : { right: `${(1 - zero) * 100}%`, width }}>
        <span
          className={`block h-full motion-safe:animate-grow ${raises ? 'origin-left' : 'origin-right'} ${muted ? 'bg-ink/40' : raises ? 'bg-up' : 'bg-down'}`}
          style={{ clipPath: raises ? POINT.right : POINT.left, animationDelay: `${300 + order * 80}ms` }}
        />
      </span>
      <span className="absolute -inset-y-[3px] w-0.5 bg-ink" style={{ left: `calc(${zero * 100}% - ${zero * 2}px)` }} />
    </span>
  )
}

const LegendItem = ({ color, point, children }) => (
  <span className="flex items-center gap-1.5">
    <span className={`h-3 w-[18px] ${color}`} style={{ clipPath: point }} />
    {children}
  </span>
)

export default function FactorsChart({ result, flight, onShowAll }) {
  const { all_factors: factors, baseline } = result
  if (!factors?.length) {
    return (
      <section data-feature="factors" className="panel flex h-full items-center justify-center p-4">
        <p className="text-center text-sm text-ink-2">No SHAP factors available.</p>
      </section>
    )
  }

  const { shown, rest } = strongest(factors)
  const bars = [
    ...shown.map((f) => ({ ...f, name: cleanFeatureName(f.feature), about: describeFactor(f.feature, f.value, flight) })),
    rest && { feature: 'rest', name: `${rest.count} others together`, impact: rest.impact, together: true },
  ].filter(Boolean)

  // The zero line moves so that both directions share one scale and no width is wasted
  const most = Math.max(0, ...bars.map((f) => f.impact))
  const least = Math.max(0, ...bars.map((f) => -f.impact))
  const span = most + least || 1

  return (
    <section data-feature="factors" className="panel flex h-full flex-col p-4">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-[19px] font-medium leading-6 tracking-[-0.03em]">Key Factors</h3>
        <button type="button" onClick={onShowAll} className="button-quiet -my-1.5 min-h-[2.25rem] px-3 text-[13px] font-medium">
          Show all {factors.length}
        </button>
      </div>
      <p className="mt-1.5 text-[13px] leading-[17px] text-ink-2">
        Percentage points added to or taken off the model&apos;s starting point of {(baseline * 100).toFixed(1)}%
      </p>
      <ul className="my-3 flex flex-1 flex-col justify-between gap-2">
        {bars.map((f, i) => (
          <li key={f.feature} className="group relative">
            <span className="flex justify-between gap-3 text-[14px] leading-[18px]">
              <span className="truncate">{f.name}</span>
              <span className="shrink-0 font-medium tabular-nums">{points(f.impact)}</span>
            </span>
            <span className="mt-1 block"><ImpactBar impact={f.impact} zero={least / span} scale={1 / span} order={i} muted={f.together} /></span>
            {f.about && (
              // The same words are in the "Show all" list, for touch and keyboard
              <span aria-hidden="true" className="pointer-events-none absolute bottom-full left-0 z-20 mb-1 max-w-full rounded-lg bg-ink px-3 py-2 text-xs leading-4 text-card opacity-0 transition-opacity duration-150 group-hover:opacity-100">
                {f.about}
              </span>
            )}
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] leading-4 text-ink-2">
        <LegendItem color="bg-up" point={POINT.right}>Increases delay risk</LegendItem>
        <LegendItem color="bg-down" point={POINT.left}>Decreases delay risk</LegendItem>
      </div>
    </section>
  )
}
