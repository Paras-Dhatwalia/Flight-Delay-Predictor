import WeatherScene from './WeatherScene'

const percent = (v) => `${Math.round(v)}%`

const ROWS = [
  { key: 'gust_kt',         label: 'Gusts',         format: (v) => `${Math.round(v)} kt` },
  { key: 'precip_pct',      label: 'Rain or snow',  format: percent },
  { key: 'thunder_pct',     label: 'Thunderstorms', format: percent },
  { key: 'low_ceiling_pct', label: 'Low cloud',     format: percent },
  { key: 'snow_in',         label: 'Snow',          format: (v) => `${v} in`, onlyAboveZero: true },
]

const show = (value, format) => (value == null ? '–' : format(value))

function AirportHeading({ name, weather, id, sunHeight }) {
  return (
    <th scope="col" className="w-1/2 p-0 font-normal">
      <span className="relative block h-32 overflow-hidden rounded-xl p-4 text-left text-white [text-shadow:0_1px_6px_rgba(10,18,34,0.55)] sm:h-36">
        <WeatherScene weather={weather} id={id} sunHeight={sunHeight} />
        <span className="relative block text-[13px] leading-5">{name}</span>
        {weather.temp_f != null && (
          <span className="relative mt-1 block text-[40px] leading-[44px] tracking-[-0.02em]">
            {Math.round(weather.temp_f)}°F
          </span>
        )}
      </span>
    </th>
  )
}

export default function ForecastPanel({ forecast, sun }) {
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
          <div className="-mx-2 mt-3 sm:-mx-3">
            <table className="w-full table-fixed border-separate border-spacing-x-2 border-spacing-y-0 text-sm sm:border-spacing-x-3">
              <thead>
                <tr>
                  <AirportHeading name="Origin" weather={forecast.origin} id="origin" sunHeight={sun.origin} />
                  <AirportHeading name="Destination" weather={forecast.dest} id="dest" sunHeight={sun.destination} />
                </tr>
              </thead>
              <tbody>
                {rows.map(({ key, label, format }) => (
                  <tr key={key}>
                    {[forecast.origin[key], forecast.dest[key]].map((value, i) => (
                      <td key={i} className="border-b border-ink/10 px-1 py-2 leading-5 sm:px-4">
                        <span className="flex flex-wrap justify-between gap-x-2">
                          <span className="text-ink-2">{label}</span>
                          <span className="tabular-nums">{show(value, format)}</span>
                        </span>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-4 text-xs leading-5 text-ink-3">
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
