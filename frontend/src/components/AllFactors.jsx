import { describeFactor, groupFactors, points } from '../utils/factors'
import { FEATURE_LABELS } from '../utils/featureLabels'
import DetailPanel from './DetailPanel'
import { ImpactBar } from './FactorsChart'

const percent = (v) => `${(v * 100).toFixed(1)}%`

// Every factor with what the model was told, in groups whose totals lead to the answer
export default function AllFactors({ result, flight, onClose }) {
  const { all_factors: factors, baseline, delay_probability: answer } = result
  const groups = groupFactors(factors)
  const most = Math.max(...factors.map((f) => Math.abs(f.impact)), 0.001)

  return (
    <DetailPanel title={`All ${factors.length} factors`} onClose={onClose}>
      <p className="max-w-prose text-[14px] leading-5 text-ink-2">
        The model starts every flight at {percent(baseline)}. Each factor then moves that up or down, in percentage points,
        to reach {percent(answer)} for this one. This shows how the model weighs a flight, not what causes a delay.
      </p>

      <dl className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {groups.map((group) => (
          <div key={group.name} className="flex flex-col justify-between gap-1.5 rounded-[10px] bg-raised px-3 py-2.5">
            <dt className="text-[13px] leading-4 text-ink-2">{group.name}</dt>
            <dd className="text-[19px] font-medium leading-6 tracking-[-0.03em]">{points(group.impact)}</dd>
          </div>
        ))}
      </dl>

      {groups.map((group) => (
        <div key={group.name} className="mt-6">
          <h4 className="text-[16px] font-medium leading-5 tracking-[-0.02em]">{group.name}</h4>
          <ul className="mt-1.5 divide-y divide-line/10">
            {group.factors.map(({ feature, impact, value }) => (
              <li key={feature} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1.5 py-2.5 sm:grid-cols-[minmax(0,1fr)_9rem_5rem]">
                <span className="min-w-0">
                  <span className="block text-[14px] font-medium leading-[18px]">{FEATURE_LABELS[feature] ?? feature.replace(/_/g, ' ')}</span>
                  <span className="block text-[13px] leading-[17px] text-ink-2">{describeFactor(feature, value, flight)}</span>
                </span>
                <span className="text-right text-[14px] font-medium tabular-nums sm:order-3">{points(impact)}</span>
                <span className="col-span-2 sm:order-2 sm:col-span-1">
                  <ImpactBar impact={impact} zero={0.5} scale={0.5 / most} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </DetailPanel>
  )
}
