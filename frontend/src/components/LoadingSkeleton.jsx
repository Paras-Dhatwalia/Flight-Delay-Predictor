import { Shape } from './Pattern'

const NAMES = ['square', 'quarter', 'half', 'diamond', 'square', 'triangle', 'circle', 'leaf']

// Tiles that light up in turn, in the place each result card will take
export default function LoadingSkeleton({ columns = 6, rows = 5, offset = 0 }) {
  return (
    <div className="panel h-full min-h-[15rem] overflow-hidden" aria-hidden="true">
      <svg viewBox={`0 0 ${columns} ${rows}`} preserveAspectRatio="xMidYMid slice" className="block h-full w-full">
        {Array.from({ length: columns * rows }, (_, i) => {
          const [x, y] = [i % columns, Math.floor(i / columns)]
          return (
            <g key={i} className="opacity-60 motion-safe:animate-tile" style={{ animationDelay: `${(x + y + offset) * 90}ms` }}>
              <Shape name={NAMES[(x * 3 + y * 5 + offset) % 8]} x={x} y={y} turn={(x + y * 3) % 4} className="fill-line/15" />
            </g>
          )
        })}
      </svg>
    </div>
  )
}
