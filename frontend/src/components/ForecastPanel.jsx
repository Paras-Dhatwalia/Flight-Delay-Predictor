const describe = (w) =>
  [
    w.temp_f != null && `${Math.round(w.temp_f)}°F`,
    w.gust_kt != null && `gusts ${Math.round(w.gust_kt)} kt`,
    w.precip_pct != null && `rain or snow ${Math.round(w.precip_pct)}%`,
    w.thunder_pct != null && `thunderstorms ${Math.round(w.thunder_pct)}%`,
    w.low_ceiling_pct != null && `low cloud ${Math.round(w.low_ceiling_pct)}%`,
    w.snow_in > 0 && `snow ${w.snow_in} in`,
  ]
    .filter(Boolean)
    .join(' · ')

export default function ForecastPanel({ forecast }) {
  return (
    <div className="p-6 border-b border-gray-100 dark:border-gray-700 text-sm text-gray-700 dark:text-gray-300">
      <h3 className="font-semibold mb-2 uppercase tracking-wide">Weather</h3>
      {forecast ? (
        <>
          <p><span className="font-medium">Origin:</span> {describe(forecast.origin)}</p>
          <p className="mt-1"><span className="font-medium">Destination:</span> {describe(forecast.dest)}</p>
          <p className="mt-2 text-xs text-gray-400 dark:text-gray-500">
            NOAA National Blend of Models, issued {forecast.issued}
          </p>
        </>
      ) : (
        <p className="text-gray-500 dark:text-gray-400">
          Not included: either the flight is outside the 3 days NOAA&apos;s forecasts cover, or NOAA can&apos;t be reached. This estimate uses flight history only.
        </p>
      )}
    </div>
  )
}
