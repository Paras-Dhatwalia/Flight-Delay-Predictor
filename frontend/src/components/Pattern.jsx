// Flat geometric tiles. Every shape fills a 1 by 1 square, so they join without gaps.
// Pass `turn` (0-3) for quarter turns clockwise.
const SHAPES = {
  square: <path d="M0 0H1V1H0z" />,
  circle: <circle cx=".5" cy=".5" r=".5" />,
  dot: <circle cx=".5" cy=".5" r=".26" />,
  quarter: <path d="M0 1V0A1 1 0 0 1 1 1z" />,
  half: <path d="M0 1V.5A.5.5 0 0 1 1 .5V1z" />,
  triangle: <path d="M0 0L1 1H0z" />,
  peak: <path d="M.5 .04L1 .96H0z" />,
  diamond: <path d="M.5 0L1 .5L.5 1L0 .5z" />,
  leaf: <path d="M0 1A1 1 0 0 1 1 0A1 1 0 0 1 0 1z" />,
  moon: <path d="M.55 .06A.45 .45 0 1 0 .95 .56A.4 .4 0 0 1 .55 .06z" />,
  petals: <path d="M0 0H.5A.5.5 0 0 1 0 .5zM1 1H.5A.5.5 0 0 1 1 .5zM.5 .5H1A.5.5 0 0 0 .5 0zM.5 .5H0A.5.5 0 0 0 .5 1z" />,
  ring: <path fillRule="evenodd" d="M.5 0a.5.5 0 1 0 0 1a.5.5 0 1 0 0-1zM.5 .26a.24.24 0 1 1 0 .48a.24.24 0 1 1 0-.48z" />,
}

export const Shape = ({ name, x = 0, y = 0, turn = 0, size = 1, className = 'fill-current' }) => (
  <g transform={`translate(${x} ${y}) scale(${size}) rotate(${turn * 90} .5 .5)`} className={className}>
    {SHAPES[name]}
  </g>
)

// One tile on its own, for example next to a word
export const Tile = ({ name, turn, className = 'h-5 w-5', fill }) => (
  <svg viewBox="0 0 1 1" className={`shrink-0 ${className}`} aria-hidden="true">
    <Shape name={name} turn={turn} className={fill} />
  </svg>
)

const BODY = 'fill-white'
const HULL = 'fill-night'

// An airliner built from tiles, nose toward the destination. The sky behind it has a sun
// by day and a moon by night, for the hour of departure.
export function PlaneMosaic({ night = false, className = '' }) {
  return (
    <svg viewBox="0 -1 9 4" preserveAspectRatio="xMidYMax slice" className={`block w-full ${className}`} aria-hidden="true" shapeRendering="geometricPrecision">
      {/* Sky */}
      <rect y="-1" width="9" height="4" className="fill-raised" />
      <Shape name="square" x={2} y={-1} className="fill-orange" />
      <Shape name="half" x={2} y={-1} className="fill-night" />
      <Shape name="square" x={3} y={-1} className="fill-sky" />
      <Shape name="square" x={5} y={-1} className="fill-sage" />
      <Shape name="diamond" x={5} y={-1} className="fill-coral" />
      <Shape name="quarter" x={6} y={-1} turn={2} className="fill-sky" />
      <Shape name="square" x={8} y={-1} className="fill-orange" />
      <Shape name="triangle" x={8} y={-1} turn={2} className="fill-sage" />
      <Shape name="square" x={2} className="fill-sage" />
      <Shape name="quarter" x={2} turn={3} className="fill-sky" />
      <Shape name="square" x={4} className="fill-orange" />
      <Shape name="triangle" x={4} turn={1} className="fill-coral" />
      <Shape name="square" x={6} className={night ? HULL : 'fill-sky'} />
      <Shape name={night ? 'moon' : 'circle'} x={6} className={night ? BODY : 'fill-lime'} />
      <Shape name="half" x={7} className="fill-sage" />
      <Shape name="square" x={8} className="fill-sky" />
      <Shape name="leaf" x={8} className="fill-lime" />

      <Shape name="square" x={0} y={2} className="fill-sage" />
      <Shape name="square" x={1} y={2} className="fill-raised" />
      <Shape name="diamond" x={1} y={2} className="fill-sky" />
      <Shape name="square" x={2} y={2} className="fill-orange" />
      <Shape name="square" x={5} y={2} className="fill-sky" />
      <Shape name="square" x={6} y={2} className="fill-sage" />
      <Shape name="square" x={7} y={2} className="fill-coral" />
      <Shape name="quarter" x={7} y={2} turn={1} className="fill-orange" />
      <Shape name="square" x={8} y={2} className="fill-raised" />
      <Shape name="triangle" x={8} y={2} turn={3} className="fill-sky" />

      {/* Aircraft */}
      <path d="M0 -.72H.62L2 1.02H0z" className="fill-coral" />
      <Shape name="quarter" y={1} turn={3} className={BODY} />
      <rect x="0.98" y="1" width="7.04" height="1" className={BODY} />
      <Shape name="quarter" x={8} y={1} className={BODY} />
      {Array.from({ length: 11 }, (_, i) => (
        <circle key={i} cx={1.5 + i * 0.5} cy="1.4" r="0.105" className={HULL} />
      ))}
      <path d="M7.35 1.24H8A.75.75 0 0 1 8.63 1.6H7.35z" className={HULL} />
      <path d="M3 3L4 1.72H5.9L4.6 3z" className="fill-lime" />
      <path d="M5.5 2.2H6.25A.3.3 0 0 1 6.25 2.8H5.5z" className={HULL} />
    </svg>
  )
}

const FILL = {
  sky: 'fill-sky', sage: 'fill-sage', lime: 'fill-lime', coral: 'fill-coral', orange: 'fill-orange',
  night: 'fill-night', white: 'fill-white', plain: 'fill-raised',
}

// One fixed tile per letter, like signal flags: ground, shape, its colour, quarter turns
const LETTERS = {
  A: ['plain', 'triangle', 'coral', 3],  B: ['sage', 'half', 'white'],        C: ['plain', 'circle', 'lime'],
  D: ['sky', 'quarter', 'night', 1],     E: ['lime'],                         F: ['plain', 'leaf', 'coral'],
  G: ['orange'],                         H: ['sage', 'diamond', 'lime'],      I: ['sky'],
  J: ['plain', 'quarter', 'sage', 3],    K: ['coral', 'triangle', 'orange', 2], L: ['sage'],
  M: ['sky', 'half', 'white'],           N: ['lime', 'leaf', 'night', 1],     O: ['coral', 'circle', 'night'],
  P: ['orange', 'half', 'coral', 1],     Q: ['plain', 'diamond', 'orange'],   R: ['plain', 'quarter', 'sky'],
  S: ['coral'],                          T: ['sky', 'half', 'white', 2],      U: ['plain', 'half', 'sage'],
  V: ['lime', 'triangle', 'sage'],       W: ['sky', 'petals', 'lime'],        X: ['plain', 'diamond', 'coral'],
  Y: ['orange', 'quarter', 'lime', 2],   Z: ['sage', 'leaf', 'sky'],
}

// Rows of letters set in tiles
export const TileText = ({ rows, className = '' }) => (
  <svg viewBox={`0 0 ${rows[0].length} ${rows.length}`} preserveAspectRatio="xMidYMin slice" className={`block ${className}`} aria-hidden="true">
    {rows.map((row, y) =>
      [...row].map((letter, x) => {
        const [ground, shape, color, turn] = LETTERS[letter]
        return (
          <g key={`${x}-${y}`}>
            {/* A hair wider than the cell, so no seams show between tiles */}
            <rect x={x} y={y} width="1.02" height="1.02" className={FILL[ground]} />
            {shape && <Shape name={shape} x={x} y={y} turn={turn} className={FILL[color]} />}
          </g>
        )
      })
    )}
  </svg>
)
