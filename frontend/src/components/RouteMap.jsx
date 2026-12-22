import { AIRPORTS, MAP_SIZE, US_OUTLINE } from '../utils/mapData'
import { riskStyle } from '../utils/risk'
import { PLANE_PATH } from './Icons'

const [WIDTH, HEIGHT] = MAP_SIZE
const code = (value) => value.trim().toUpperCase()

// A curve that always bows upwards, higher for longer routes
function routeCurve([x1, y1], [x2, y2]) {
  const length = Math.hypot(x2 - x1, y2 - y1)
  const cx = (x1 + x2) / 2
  const cy = (y1 + y2) / 2 - length * 0.3
  return {
    length,
    d: `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`,
    mid: [(x1 + 2 * cx + x2) / 4, (y1 + 2 * cy + y2) / 4],
    heading: (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI + 90,
  }
}

function Endpoint({ name, at: [x, y], labelAbove }) {
  return (
    <g>
      <circle cx={x} cy={y} r="13" className="fill-band-ink/20" />
      <circle cx={x} cy={y} r="6" className="fill-band-ink" />
      <text
        x={Math.min(Math.max(x, 48), WIDTH - 48)}
        y={labelAbove ? y - 22 : y + 42}
        textAnchor="middle"
        className="fill-band-ink stroke-band font-mono text-[28px]"
        strokeWidth="6"
        paintOrder="stroke"
      >
        {name}
      </text>
    </g>
  )
}

// Every dot is an airport from the training data, sized by its traffic
export default function RouteMap({ origin, destination, riskLevel }) {
  const from = code(origin)
  const to = code(destination)
  const start = AIRPORTS[from]
  const end = AIRPORTS[to]
  const route = start && end && from !== to ? routeCurve(start, end) : null

  // Keep the two codes apart on short hops, and inside the map near its lower edge
  const close = route && Math.abs(start[0] - end[0]) < 80 && Math.abs(start[1] - end[1]) < 70
  const labelAbove = ([, y], other) => y > HEIGHT - 48 || (close && y < other[1])

  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="block h-auto w-full" aria-hidden="true">
      <path d={US_OUTLINE} className="fill-band-land" />
      {Object.entries(AIRPORTS).map(([name, [x, y, r]]) => (
        <circle key={name} cx={x} cy={y} r={r} className="fill-band-dot" />
      ))}
      {route && (
        <g className={riskLevel ? riskStyle(riskLevel).text : 'text-band-ink'}>
          <path
            key={from + to}
            d={route.d}
            pathLength="1"
            strokeDasharray="1"
            fill="none"
            stroke="currentColor"
            strokeWidth="4"
            strokeLinecap="round"
            className="transition-colors duration-300 motion-safe:animate-route"
          />
          {route.length > 120 && (
            <g transform={`translate(${route.mid}) rotate(${route.heading}) scale(1.8) translate(-11.5 -12)`}>
              <path d={PLANE_PATH} fill="currentColor" className="stroke-band" strokeWidth="2.5" paintOrder="stroke" />
            </g>
          )}
        </g>
      )}
      {start && <Endpoint name={from} at={start} labelAbove={labelAbove(start, end)} />}
      {end && from !== to && <Endpoint name={to} at={end} labelAbove={labelAbove(end, start)} />}
    </svg>
  )
}
