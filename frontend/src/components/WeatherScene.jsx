import { clamp, mix } from '../utils/sphere'

const WIDTH = 320
const HEIGHT = 150

// Sky colours from top to horizon, by how high the sun is
const SKIES = [
  { sun: -0.2,  top: [9, 14, 30],    low: [28, 42, 74] },
  { sun: -0.02, top: [24, 36, 74],   low: [168, 98, 88] },
  { sun: 0.12,  top: [30, 74, 138],  low: [148, 138, 150] },
  { sun: 0.4,   top: [22, 78, 158],  low: [84, 146, 206] },
]
const OVERCAST = { day: [[52, 64, 84], [98, 112, 134]], night: [[14, 18, 28], [38, 46, 62]] }

const blend = (a, b, t) => a.map((v, i) => mix(v, b[i], t))
const rgb = (c) => `rgb(${c.map(Math.round).join(' ')})`

function skyAt(sun) {
  const i = SKIES.findIndex((s) => sun < s.sun)
  if (i === 0) return SKIES[0]
  if (i === -1) return SKIES[SKIES.length - 1]
  const [a, b] = [SKIES[i - 1], SKIES[i]]
  const t = (sun - a.sun) / (b.sun - a.sun)
  return { top: blend(a.top, b.top, t), low: blend(a.low, b.low, t) }
}

// Fixed scatter, so the same forecast always gives the same picture
const scatter = (i, salt) => {
  const n = Math.sin(i * 127.1 + salt * 311.7) * 43758.5453
  return n - Math.floor(n)
}

// Turns noise into cloud of one colour, denser the further it is above the level
const cloudMatrix = (color, level) =>
  [...color.map((c) => `0 0 0 0 ${(c / 255).toFixed(3)}`), `5 0 0 0 ${(-5 * level).toFixed(3)}`].join(' ')

// The forecast, drawn: more low cloud means more clouds, a higher chance of rain or
// snow means more of it falling, and stronger gusts slant it further
export default function WeatherScene({ weather, id, sunHeight }) {
  const share = (v) => clamp((v ?? 0) / 100, 0, 1)
  const wet = share(weather.precip_pct)
  const cloud = Math.max(share(weather.low_ceiling_pct), wet * 0.9)
  const gloom = clamp(Math.max(wet, cloud * 0.85) * 1.15, 0, 1)
  const day = clamp((sunHeight + 0.12) / 0.3, 0, 1)
  const snowing = weather.snow_in > 0 || (weather.temp_f != null && weather.temp_f <= 32)
  const slant = clamp((weather.gust_kt ?? 0) / 45, 0, 1) * 20

  const sky = skyAt(sunHeight)
  const grey = (i) => blend(OVERCAST.night[i], OVERCAST.day[i], day)
  const cloudFill = blend(blend([44, 54, 78], [172, 190, 214], day), blend([32, 38, 52], [104, 116, 136], day), gloom)
  const cloudLight = blend(cloudFill, [255, 255, 255], 0.14 + 0.22 * day * (1 - gloom))

  // Noise above this level becomes cloud, so a lower level covers more of the sky
  const level = mix(0.6, 0.3, cloud)
  const drops = Array.from({ length: Math.round(wet * 90) }, (_, i) => ({
    x: scatter(i, 1) * (WIDTH + 30),
    y: scatter(i, 2) * (HEIGHT + 20) - 20,
    size: 0.5 + scatter(i, 3) * 0.7,
  }))

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      preserveAspectRatio="xMaxYMid slice"
      className="absolute inset-0 h-full w-full"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={`sky-${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={rgb(blend(sky.top, grey(0), gloom))} />
          <stop offset="1" stopColor={rgb(blend(sky.low, grey(1), gloom))} />
        </linearGradient>
        <radialGradient id={`sun-${id}`}>
          <stop offset="0" stopColor="#fff6dc" />
          <stop offset="0.2" stopColor="#ffedb8" />
          <stop offset="0.26" stopColor="#ffdf94" stopOpacity="0.5" />
          <stop offset="1" stopColor="#ffd884" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={`fade-${id}`}>
          <stop offset="0" stopColor="#fff" stopOpacity="0.4" />
          <stop offset="0.7" stopColor="#fff" />
        </linearGradient>
        <mask id={`mask-${id}`}>
          <rect width={WIDTH} height={HEIGHT} fill={`url(#fade-${id})`} />
        </mask>
        {[cloudFill, cloudLight].map((color, i) => (
          <filter key={i} id={`cloud-${i}-${id}`} x="0" y="0" width="100%" height="100%" colorInterpolationFilters="sRGB">
            <feTurbulence type="fractalNoise" baseFrequency="0.011 0.024" numOctaves="5" seed={id === 'origin' ? 4 : 11} />
            <feColorMatrix values={cloudMatrix(color, i ? level + 0.07 : level)} />
          </filter>
        ))}
      </defs>

      <rect width={WIDTH} height={HEIGHT} fill={`url(#sky-${id})`} />
      {day < 0.5 &&
        Array.from({ length: 46 }, (_, i) => (
          <circle
            key={i}
            cx={scatter(i, 4) * WIDTH}
            cy={scatter(i, 5) * HEIGHT * 0.85}
            r={0.4 + scatter(i, 6) * 0.7}
            fill="#ffffff"
            opacity={(1 - day * 2) * (1 - gloom) * (0.3 + 0.7 * scatter(i, 7))}
          />
        ))}
      {sunHeight > -0.02 && (
        <circle
          cx="270"
          cy={mix(HEIGHT - 14, 40, clamp(sunHeight / 0.4, 0, 1))}
          r="62"
          fill={`url(#sun-${id})`}
          opacity={clamp(1.1 - gloom * 1.3, 0, 1)}
        />
      )}
      {cloud > 0.02 && (
        <g mask={`url(#mask-${id})`}>
          <rect width={WIDTH} height={HEIGHT} filter={`url(#cloud-0-${id})`} />
          <rect width={WIDTH} height={HEIGHT} filter={`url(#cloud-1-${id})`} />
        </g>
      )}
      {weather.thunder_pct >= 20 && (
        <path
          d="M262 34 250 62l9 3-15 27 7 3-12 32"
          fill="none"
          stroke="#fff3c4"
          strokeWidth="2.5"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      )}
      <g stroke="#dbe7f7" strokeWidth="1" strokeLinecap="round">
        {drops.map(({ x, y, size }, i) =>
          snowing ? (
            <circle key={i} cx={x} cy={y} r={size * 1.9} stroke="none" fill="#ffffff" opacity={size * 0.75} />
          ) : (
            <line key={i} x1={x} y1={y} x2={x - slant * size} y2={y + 20 * size} opacity={size * 0.55} />
          )
        )}
      </g>
    </svg>
  )
}
