import { FEATURE_LABELS } from '../utils/featureLabels'

const cleanFeatureName = (name) => FEATURE_LABELS[name] || name.replace(/_/g, ' ')

// impact is a change in delay probability: 0.03 = +3 percentage points
const points = (v, digits = 1) =>
  `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(digits)} pts`

function Factor({ feature, impact, share }) {
  const raises = impact >= 0
  return (
    <li
      tabIndex={0}
      className="group relative grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-2 rounded-lg py-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent sm:grid-cols-[13rem_minmax(0,1fr)_5.5rem] sm:py-1.5"
    >
      <span className="text-sm leading-5">{cleanFeatureName(feature)}</span>
      <span className="text-right tabular-nums text-sm leading-5 sm:order-last">{points(impact)}</span>

      {/* Bars start at the centre line: right adds risk, left takes it off */}
      <span className="relative col-span-2 h-3 sm:col-span-1 sm:h-5">
        <span className="absolute inset-y-0 left-1/2 w-px bg-ink/25 sm:-inset-y-1.5" />
        <span
          className={`absolute inset-y-0 my-auto h-3 transition-opacity motion-safe:animate-grow duration-150 group-hover:opacity-80 ${
            raises ? 'left-1/2 ml-px origin-left rounded-r bg-up' : 'right-1/2 origin-right rounded-l bg-down'
          }`}
          style={{ width: `${share * 50}%` }}
        />
      </span>

      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-10 -translate-x-1/2 whitespace-nowrap rounded-lg bg-ink px-3 py-2 text-xs leading-4 text-card opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100"
      >
        {cleanFeatureName(feature)}
        <span className="block tabular-nums">Impact: {points(impact, 2)}</span>
      </span>
    </li>
  )
}

const LegendItem = ({ color, children }) => (
  <span className="flex items-center gap-2">
    <span className={`h-3 w-3 rounded-sm ${color}`} />
    {children}
  </span>
)

export default function FactorsChart({ factors }) {
  if (!factors || factors.length === 0) {
    return (
      <p className="py-4 text-center text-sm text-ink-2">
        No SHAP factors available.
      </p>
    )
  }

  const largest = Math.max(...factors.map((f) => Math.abs(f.impact))) || 1

  return (
    <div>
      <h3 className="text-base font-bold leading-6">Key Factors</h3>
      <p className="mt-1 text-[13px] leading-5 text-ink-2">
        Percentage points added to or taken off the average delay chance
      </p>
      <ul className="mt-4">
        {factors.map((f) => (
          <Factor key={f.feature} {...f} share={Math.abs(f.impact) / largest} />
        ))}
      </ul>
      <div className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-xs leading-4 text-ink-2">
        <LegendItem color="bg-up">Increases delay risk</LegendItem>
        <LegendItem color="bg-down">Decreases delay risk</LegendItem>
      </div>
    </div>
  )
}
