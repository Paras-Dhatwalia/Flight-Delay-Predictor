import { clamp } from '../utils/sphere'
import { Shape } from './Pattern'

// The forecast as four tiles: sun or moon behind cloud, rain or snow, wind, and storms.
// More of a shape means more of that weather. Without a forecast, only the outlines of the idea.
export default function WeatherTiles({ weather, sunHeight = 1, className = '' }) {
  if (!weather) {
    return (
      <svg viewBox="0 0 4 2" className={`block ${className}`} aria-hidden="true">
        <Shape name="circle" />
        <Shape name="leaf" x={1} />
        <Shape name="quarter" x={2} />
        <Shape name="triangle" x={3} turn={2} />
        <Shape name="half" x={1} y={1} />
        <Shape name="diamond" x={3} y={1} />
        <Shape name="quarter" x={0} y={1} turn={2} />
        <Shape name="half" x={2} y={1} turn={2} />
      </svg>
    )
  }

  const share = (v) => clamp((v ?? 0) / 100, 0, 1)
  const cloud = Math.max(share(weather.low_ceiling_pct), share(weather.precip_pct) * 0.9)
  const night = sunHeight < -0.02
  const snow = weather.snow_in > 0 || (weather.temp_f != null && weather.temp_f <= 32)
  const wet = share(weather.precip_pct)
  const drops = wet < 0.1 ? 0 : Math.max(1, Math.round(wet * 4))
  const bands = clamp(Math.round((weather.gust_kt ?? 0) / 12), 0, 4)
  const storm = weather.thunder_pct >= 10

  return (
    <svg viewBox="0 0 4 1" className={`block ${className}`} aria-hidden="true">
      {/* Sun or moon, covered as cloud increases */}
      <Shape name="square" className={night ? 'fill-night' : 'fill-white'} />
      <Shape name="circle" x={0.16} y={0.16} size={0.68} className="fill-orange" />
      {night && cloud < 0.3 && <Shape name="circle" x={0.34} y={0.1} size={0.6} className="fill-night" />}
      {cloud >= 0.3 && <rect y={1 - cloud * 0.72} width="1" height={cloud * 0.72} className={night ? 'fill-white' : 'fill-night'} />}
      {cloud >= 0.3 && <Shape name="half" x={0} y={0.5 - cloud * 0.36} size={0.5} className={night ? 'fill-white' : 'fill-night'} />}
      {cloud >= 0.3 && <Shape name="half" x={0.5} y={0.5 - cloud * 0.36} size={0.5} className={night ? 'fill-white' : 'fill-night'} />}

      {/* Rain as leaves, snow as diamonds */}
      <Shape name="square" x={1} className={drops ? 'fill-sky' : 'fill-white/40'} />
      {[[0, 0], [1, 1], [1, 0], [0, 1]].map(([x, y], i) => (
        <Shape
          key={i}
          name={i < drops ? (snow ? 'diamond' : 'leaf') : 'dot'}
          x={1.06 + x * 0.47}
          y={0.06 + y * 0.47}
          size={0.41}
          className={i < drops ? 'fill-night' : 'fill-night/15'}
        />
      ))}

      {/* Gusts: one band for every 12 knots or so */}
      <g transform="translate(2 -1)">
      <Shape name="square" y={1} className="fill-orange" />
      {[4, 3, 2, 1].filter((n) => n <= bands).map((n) => (
        <path key={n} d={`M${n * 0.25 - 0.07} 2A${n * 0.25 - 0.07} ${n * 0.25 - 0.07} 0 0 0 0 ${2 - n * 0.25 + 0.07}`} fill="none" strokeWidth="0.12" className="stroke-night" />
      ))}

      </g>

      {/* Thunder */}
      <g transform="translate(2 -1)">
      <Shape name="square" x={1} y={1} className={storm ? 'fill-lime' : 'fill-white/40'} />
      <path d="M1.62 1.1L1.2 1.58H1.48L1.38 1.9L1.8 1.42H1.52z" className={storm ? 'fill-night' : 'fill-night/15'} />
      </g>
    </svg>
  )
}
