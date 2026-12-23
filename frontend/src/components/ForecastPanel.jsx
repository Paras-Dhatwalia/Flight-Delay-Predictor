import { code, issuedAt } from '../utils/flightInfo'
import { clamp } from '../utils/sphere'
import { sunHeights } from '../utils/sunHeights'
import WeatherTiles from './WeatherTiles'

const percent = (v) => `${Math.round(v)}%`

// `full` is the value that fills the bar
const ROWS = [
  { key: 'wind_kt',         label: 'Wind',          full: 60,  format: (v) => `${Math.round(v)} kt` },
  { key: 'gust_kt',         label: 'Gusts',         full: 60,  format: (v) => `${Math.round(v)} kt` },
  { key: 'precip_pct',      label: 'Rain or snow',  full: 100, format: percent },
  { key: 'thunder_pct',     label: 'Thunderstorms', full: 100, format: percent },
  { key: 'low_ceiling_pct', label: 'Low cloud',     full: 100, format: percent },
  { key: 'snow_in',         label: 'Snow',          full: 12,  format: (v) => `${v} in`, onlyAboveZero: true },
]

const show = (value, format) => (value == null ? '–' : format(value))

const Heading = ({ name, airport, weather, sunHeight, color }) => (
  <th scope="col" className={`w-1/2 p-0 text-left font-normal text-night ${color}`}>
    <WeatherTiles weather={weather} sunHeight={sunHeight} className="w-full" />
    <span className="block px-2.5 pb-2 pt-1.5">
      <span className="block text-[13px] leading-4">{name}</span>
      <span className="flex min-h-[1.75rem] items-baseline justify-between gap-1">
        <span className="text-[15px] font-medium leading-7">{airport}</span>
        {weather.temp_f != null && (
          <span className="text-[30px] font-medium leading-7 tracking-[-0.055em] xl:text-[23px] roomy:text-[30px]">{Math.round(weather.temp_f)}°F</span>
        )}
      </span>
    </span>
  </th>
)

// Both bars start at the middle, so the two airports can be compared at a glance
const Bar = ({ value, full, color, side }) => (
  <span className={`mt-1.5 flex h-1.5 bg-line/10 ${side === 'left' ? 'justify-end' : ''}`}>
    <span className={color} style={{ width: `${clamp((value ?? 0) / full, 0, 1) * 100}%` }} />
  </span>
)

const MISSING = {
  too_far_ahead: "NOAA's forecast doesn't reach this flight yet. It covers about the next 3 days, so predict again closer to departure.",
  not_covered: "NOAA's forecast doesn't cover one of these airports.",
  unavailable: "NOAA's forecast can't be reached right now.",
}

export default function ForecastPanel({ result, flight, onRetry }) {
  const { forecast, forecast_status: status } = result
  const sun = sunHeights(flight)
  const rows = forecast
    ? ROWS.filter(({ key, onlyAboveZero }) =>
        [forecast.origin[key], forecast.dest[key]].some((v) => (onlyAboveZero ? v > 0 : v != null))
      )
    : []

  return (
    <section data-feature="weather" className="panel flex h-full flex-col p-4">
      <h3 className="text-[19px] font-medium leading-6 tracking-[-0.03em]">Weather</h3>
      {forecast ? (
        <>
          <div className="mt-2.5 overflow-hidden rounded-t-[10px]">
            <table className="w-full table-fixed border-collapse text-[13.5px]">
              <thead>
                <tr>
                  <Heading name="Origin" airport={code(flight.origin)} weather={forecast.origin} sunHeight={sun.origin} color="bg-sky" />
                  <Heading name="Destination" airport={code(flight.destination)} weather={forecast.dest} sunHeight={sun.destination} color="bg-sage" />
                </tr>
              </thead>
              <tbody>
                {rows.map(({ key, label, format, full }) => (
                  <tr key={key}>
                    <td className="relative p-0 pr-px pt-2.5 leading-4 xl:pt-4 xl:short:pt-2.5">
                      <span className="block font-medium tabular-nums">{show(forecast.origin[key], format)}</span>
                      <span className="absolute left-full top-2.5 z-10 xl:top-4 xl:short:top-2.5 -translate-x-1/2 whitespace-nowrap text-ink-2">{label}</span>
                      <Bar value={forecast.origin[key]} full={full} color="bg-sky" side="left" />
                    </td>
                    <td className="p-0 pl-px pt-2.5 text-right leading-4 xl:pt-4 xl:short:pt-2.5">
                      <span className="block font-medium tabular-nums">{show(forecast.dest[key], format)}</span>
                      <Bar value={forecast.dest[key]} full={full} color="bg-sage" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-auto pt-3 text-[12px] leading-4 text-ink-3">
            NOAA National Blend of Models, issued {issuedAt(forecast.issued, flight.origin)}
          </p>
        </>
      ) : (
        <>
          <div className="mt-2.5 flex overflow-hidden rounded-[10px] bg-raised text-ink/15">
            <WeatherTiles className="w-1/2" />
            <WeatherTiles className="w-1/2" />
          </div>
          <p className="mt-3 max-w-prose text-[14px] leading-5 text-ink-2">
            Not included. {MISSING[status] ?? MISSING.unavailable} This estimate uses flight history only.
          </p>
          {status === 'unavailable' && (
            <button type="button" onClick={onRetry} className="button-main mt-3 min-h-[2.5rem] self-start px-3.5 text-[14px] font-medium">Try again</button>
          )}
        </>
      )}
    </section>
  )
}
