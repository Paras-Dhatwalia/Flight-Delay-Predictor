import { clamp } from '../utils/sphere'
import { Shape } from './Pattern'

const STREAKS = [
  'M2 .5H2.72A.14 .14 0 1 0 2.58 .36',
  'M2 .66H2.56A.12 .12 0 1 1 2.44 .78',
  'M2 .34H2.3A.11 .11 0 1 0 2.19 .23',
  'M2 .82H2.24',
]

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

      {/* Rain as leaves, snow as diamonds. A quiet tile stays empty. */}
      {drops > 0 && <Shape name="square" x={1} className="fill-white/45" />}
      {[[0, 0], [1, 1], [1, 0], [0, 1]].slice(0, drops).map(([x, y], i) => (
        <Shape key={i} name={snow ? 'diamond' : 'leaf'} x={1.06 + x * 0.47} y={0.06 + y * 0.47} size={0.41} className="fill-night" />
      ))}

      {/* Gusts: one streak for every 12 knots or so, the lower ones curling over */}
      <Shape name="square" x={2} className="fill-orange" />
      {STREAKS.slice(0, bands).map((d) => (
        <path key={d} d={d} fill="none" strokeWidth="0.085" className="stroke-night" />
      ))}

      {/* Thunder */}
      {storm && (
        <>
          <Shape name="square" x={3} className="fill-lime" />
          <path d="M3.62 .1L3.2 .58H3.48L3.38 .9L3.8 .42H3.52z" className="fill-night" />
        </>
      )}
    </svg>
  )
}
