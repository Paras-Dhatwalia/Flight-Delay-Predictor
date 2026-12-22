import GaugeMeter from './GaugeMeter'
import FactorsChart from './FactorsChart'
import ForecastPanel from './ForecastPanel'
import { riskStyle } from '../utils/risk'
import { sunHeights } from '../utils/sunHeights'

export default function PredictionResult({ result, flight }) {
  const { delay_probability, risk_level, top_factors, threshold_used, forecast } = result

  return (
    <div className="mt-6 grid overflow-hidden rounded-2xl border border-ink/10 bg-card motion-safe:animate-rise lg:mt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      {/* Dial and risk level */}
      <div className="border-b border-ink/10 p-5 sm:p-8 lg:border-r">
        <GaugeMeter probability={delay_probability} riskLevel={risk_level} threshold={threshold_used} />

        <div className="mt-8">
          <p className="text-[13px] leading-5 text-ink-2">Risk Level</p>
          <p className="mt-1 flex items-center gap-3 text-[28px] leading-9">
            <span className={`h-3.5 w-3.5 shrink-0 rounded-full ${riskStyle(risk_level).bg}`} />
            {risk_level}
          </p>
          <p className="mt-2 text-sm leading-5 text-ink-2">
            {risk_level === 'High'
              ? 'High chance of a 15+ min arrival delay.'
              : risk_level === 'Medium'
              ? 'Moderate delay risk. Monitor before departure.'
              : 'Low delay risk based on historical patterns.'}
          </p>
        </div>

        <dl className="mt-6 grid grid-cols-2 border-t border-ink/10 pt-4">
          <div>
            <dt className="text-[13px] leading-5 text-ink-2">Probability</dt>
            <dd className="mt-1 tabular-nums text-lg leading-6">{(delay_probability * 100).toFixed(1)}%</dd>
          </div>
          <div>
            <dt className="flex items-center gap-2 text-[13px] leading-5 text-ink-2">
              {/* Same mark as on the dial */}
              <span className="h-3.5 w-[3px] rounded-full bg-ink" />
              Threshold
            </dt>
            <dd className="mt-1 tabular-nums text-lg leading-6">{(threshold_used * 100).toFixed(0)}%</dd>
          </div>
        </dl>
      </div>

      <ForecastPanel forecast={forecast} sun={sunHeights(flight)} />

      {/* SHAP factors */}
      <div className="p-5 sm:p-8 lg:col-span-2">
        <FactorsChart factors={top_factors} />
      </div>
    </div>
  )
}
