import { RadialBarChart, RadialBar, PolarAngleAxis } from 'recharts'

// Colour follows the API's risk level so the gauge and badge always agree
const COLORS = { Low: '#22c55e', Medium: '#eab308', High: '#ef4444' }

export default function GaugeMeter({ probability, riskLevel, size = 200 }) {
  const pct = Math.round(probability * 100)
  const color = COLORS[riskLevel] || COLORS.Medium
  const data = [{ value: pct, fill: color }]

  return (
    <div className="relative flex items-center justify-center">
      <RadialBarChart
        width={size}
        height={size}
        cx={size / 2}
        cy={size / 2}
        innerRadius={size * 0.35}
        outerRadius={size * 0.48}
        barSize={size * 0.08}
        data={data}
        startAngle={90}
        endAngle={-270}
      >
        <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
        <RadialBar
          dataKey="value"
          cornerRadius={size * 0.04}
          background={{ fill: '#e5e7eb' }}
        />
      </RadialBarChart>
      {/* Center label */}
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span
          className="text-3xl font-bold"
          style={{ color }}
        >
          {pct}%
        </span>
        <span className="text-xs text-gray-500 dark:text-gray-400 mt-1">
          Delay Prob.
        </span>
      </div>
    </div>
  )
}
