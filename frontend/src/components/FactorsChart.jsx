import { FEATURE_LABELS } from '../utils/featureLabels'
import { Tile } from './Pattern'

const cleanFeatureName = (name) => FEATURE_LABELS[name] || name.replace(/_/g, ' ')

// impact is a change in delay probability: 0.03 = +3 percentage points
const points = (v, digits = 1) =>
  `${v >= 0 ? '+' : '−'}${Math.abs(v * 100).toFixed(digits)} pts`

// One shape for each kind of factor
const KINDS = [
  [/temp|wind|gust|thunder|precip|snow|ceiling|visibility/, { name: 'leaf' }],          // weather
  [/minute$|hour_delay|week|month|holiday/, { name: 'quarter' }],                      // time
  [/airline|aircraft/, { name: 'triangle' }],                                          // carrier
  [/route|distance|scheduled/, { name: 'diamond' }],                                   // route
  [/./, { name: 'half' }],                                                             // airport
]
const kindOf = (feature) => KINDS.find(([pattern]) => pattern.test(feature))[1]

function Factor({ feature, impact, share }) {
  const raises = impact >= 0
  return (
    <li
      tabIndex={0}
      className="group relative grid grid-cols-[2rem_minmax(0,1fr)_auto] items-center gap-x-2.5 gap-y-1 rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
    >
      <span className="row-span-2 flex h-8 w-8 items-center justify-center bg-raised text-ink-2">
        <Tile {...kindOf(feature)} className="h-8 w-8" fill="fill-current" />
      </span>
      <span className="truncate text-[14px] font-medium leading-[18px]">{cleanFeatureName(feature)}</span>
      <span className="text-right text-[14px] font-bold leading-[18px] tabular-nums">{points(impact)}</span>

      {/* Bars start at the centre line: right adds risk, left takes it off */}
      <span className="relative col-span-2 h-2.5 bg-raised">
        <span
          className={`absolute inset-y-0 min-w-[10px] transition-opacity duration-150 group-hover:opacity-80 motion-safe:animate-grow ${
            raises
              ? 'left-1/2 origin-left bg-up [clip-path:polygon(0_0,calc(100%-5px)_0,100%_50%,calc(100%-5px)_100%,0_100%)]'
              : 'right-1/2 origin-right bg-down [clip-path:polygon(5px_0,100%_0,100%_100%,5px_100%,0_50%)]'
          }`}
          style={{ width: `${share * 50}%` }}
        />
        <span className="absolute -inset-y-0.5 left-1/2 -ml-px w-0.5 bg-ink" />
      </span>

      <span
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-20 mb-1 -translate-x-1/2 whitespace-nowrap rounded-lg bg-ink px-3 py-2 text-xs font-medium leading-4 text-card opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100"
      >
        {cleanFeatureName(feature)}
        <span className="block tabular-nums">Impact: {points(impact, 2)}</span>
      </span>
    </li>
  )
}

const LegendItem = ({ color, children }) => (
  <span className="flex items-center gap-1.5">
    <span className={`h-2.5 w-4 ${color}`} />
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

  const largest = Math.max(...factors.map((f) => Math.abs(f.impact))) || 1

  return (
    <section data-feature="factors" className="panel flex h-full flex-col p-4">
      <h3 className="text-[17px] font-bold leading-6 tracking-[-0.02em]">Key Factors</h3>
      <p className="text-[13px] leading-[17px] text-ink-2">
        Percentage points added to or taken off the average delay chance
      </p>
      <ul className="my-3 flex flex-1 flex-col justify-between gap-2.5">
        {factors.map((f) => (
          <Factor key={f.feature} {...f} share={Math.abs(f.impact) / largest} />
        ))}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[12px] leading-4 text-ink-2">
        <LegendItem color="bg-up [clip-path:polygon(0_0,70%_0,100%_50%,70%_100%,0_100%)]">Increases delay risk</LegendItem>
        <LegendItem color="bg-down [clip-path:polygon(30%_0,100%_0,100%_100%,30%_100%,0_50%)]">Decreases delay risk</LegendItem>
      </div>
    </section>
  )
}
