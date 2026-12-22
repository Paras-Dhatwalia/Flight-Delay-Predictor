const percent = (v) => `${Math.round(v)}%`

const ROWS = [
  { key: 'gust_kt',         label: 'Gusts',         format: (v) => `${Math.round(v)} kt` },
  { key: 'precip_pct',      label: 'Rain or snow',  format: percent },
  { key: 'thunder_pct',     label: 'Thunderstorms', format: percent },
  { key: 'low_ceiling_pct', label: 'Low cloud',     format: percent },
  { key: 'snow_in',         label: 'Snow',          format: (v) => `${v} in`, onlyAboveZero: true },
]

const show = (value, format) => (value == null ? '–' : format(value))

function AirportHeading({ name, weather }) {
  return (
    <th scope="col" className="w-[30%] pb-3 text-left align-bottom font-normal">
      <span className="block text-[13px] leading-5 text-ink-2">{name}</span>
      {weather.temp_f != null && (
        <span className="mt-1 block text-[28px] leading-8">{Math.round(weather.temp_f)}°F</span>
      )}
    </th>
  )
}

export default function ForecastPanel({ forecast }) {
  const rows = forecast
    ? ROWS.filter(({ key, onlyAboveZero }) =>
        [forecast.origin[key], forecast.dest[key]].some((v) => (onlyAboveZero ? v > 0 : v != null))
      )
    : []

  return (
    <div className="border-b border-ink/10 p-5 sm:p-8">
      <h3 className="text-base font-bold leading-6">Weather</h3>
      {forecast ? (
        <>
          <table className="mt-3 w-full text-sm">
            <thead>
              <tr>
                <td />
                <AirportHeading name="Origin" weather={forecast.origin} />
                <AirportHeading name="Destination" weather={forecast.dest} />
              </tr>
            </thead>
            <tbody>
              {rows.map(({ key, label, format }) => (
                <tr key={key} className="border-t border-ink/10">
                  <th scope="row" className="py-2 pr-3 text-left font-normal leading-5 text-ink-2">{label}</th>
                  <td className="py-2 tabular-nums leading-5">{show(forecast.origin[key], format)}</td>
                  <td className="py-2 tabular-nums leading-5">{show(forecast.dest[key], format)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs leading-5 text-ink-3">
            NOAA National Blend of Models, issued {forecast.issued}
          </p>
        </>
      ) : (
        <p className="mt-2 max-w-prose text-sm leading-6 text-ink-2">
          Not included: either the flight is outside the 3 days NOAA&apos;s forecasts cover, or NOAA can&apos;t be reached. This estimate uses flight history only.
        </p>
      )}
    </div>
  )
}
