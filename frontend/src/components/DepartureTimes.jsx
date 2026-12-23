import { useEffect, useState } from 'react'
import { departureTimes, explainError } from '../utils/api'
import { clockTime, code, departureInfo } from '../utils/flightInfo'
import { riskStyle } from '../utils/risk'
import DetailPanel from './DetailPanel'

const percent = (v) => `${Math.round(v * 100)}%`

function difference(estimate, original) {
  const points = Math.round(estimate * 100) - Math.round(original * 100)
  if (points === 0) return 'Same'
  return `${Math.abs(points)} ${Math.abs(points) === 1 ? 'point' : 'points'} ${points > 0 ? 'higher' : 'lower'}`
}

const Side = ({ title, estimate }) => (
  <div className={`min-w-0 flex-1 rounded-[10px] px-3 py-2.5 ${estimate ? `text-night ${riskStyle(estimate.risk_level).bg}` : 'bg-raised'}`}>
    <p className="text-[13px] leading-4">{title}</p>
    {estimate ? (
      <p className="mt-1 text-[26px] font-medium leading-8 tracking-[-0.045em]">
        {percent(estimate.delay_probability)}
        <span className="ml-2 text-[17px] tracking-[-0.02em]">{estimate.risk_level}</span>
      </p>
    ) : (
      <p className="mt-1 text-[14px] leading-8 text-ink-2">Pick a time below</p>
    )}
  </div>
)

function Row({ time, original, picked, onPick }) {
  const known = time.delay_probability != null
  const name = clockTime(time.time)
  return (
    <tr
      onClick={known && !time.is_original ? () => onPick(time) : undefined}
      className={`${picked ? 'bg-raised' : ''} ${known && !time.is_original ? 'cursor-pointer hover:bg-raised' : ''}`}
    >
      <th scope="row" className="w-[5.25rem] rounded-l-lg py-0.5 pl-1.5 text-left font-medium">
        {known && !time.is_original ? (
          <button
            type="button"
            aria-pressed={picked}
            className="min-h-[2rem] w-full rounded-md text-left tabular-nums focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {name}
          </button>
        ) : (
          <span className="flex min-h-[2rem] items-center tabular-nums">{name}{time.is_original && <span className="sr-only"> (your flight)</span>}</span>
        )}
      </th>
      {known ? (
        <>
          <td className="py-0.5">
            <span className="relative block h-5 bg-raised">
              <span
                className={`absolute inset-y-0 left-0 origin-left motion-safe:animate-grow ${riskStyle(time.risk_level).bg}`}
                style={{ width: percent(time.delay_probability) }}
              />
              {time.is_original && <span className="absolute -inset-y-1 w-[3px] bg-ink" style={{ left: percent(time.delay_probability) }} />}
            </span>
          </td>
          <td className="w-[3.25rem] py-0.5 text-right font-medium tabular-nums">{percent(time.delay_probability)}</td>
          <td className="w-[4.25rem] py-0.5 pl-3 sm:w-[4.75rem]">{time.risk_level}</td>
          <td className="hidden w-[8rem] rounded-r-lg py-0.5 pr-1.5 text-right text-ink-2 sm:table-cell">
            {time.is_original ? <span className="font-medium text-ink">Your flight</span> : difference(time.delay_probability, original.delay_probability)}
          </td>
        </>
      ) : (
        <td colSpan={4} className="py-0.5 text-ink-2">No estimate</td>
      )}
    </tr>
  )
}

// The same flight at other hours of its day. Every row comes from the model and forecast that
// answered the flight itself, so the rows can be compared.
export default function DepartureTimes({ result, flight, onUse, onRefresh, onClose }) {
  const [day, setDay] = useState(null)
  const [problem, setProblem] = useState(null)
  const [attempt, setAttempt] = useState(0)
  const [picked, setPicked] = useState(null)

  useEffect(() => {
    const request = new AbortController()
    setProblem(null)
    departureTimes(flight, request.signal)
      .then(setDay)
      .catch((err) => !request.signal.aborted && setProblem(explainError(err).message))
    return () => request.abort()
  }, [flight, attempt])

  const original = day?.times.find((time) => time.is_original)
  const matches = day && day.model_used === result.model_used && original.delay_probability === result.delay_probability
  const missing = day?.times.some((time) => time.delay_probability == null)
  const from = code(flight.origin)

  return (
    <DetailPanel title="Compare departure times" onClose={onClose}>
      <p className="max-w-prose text-[14px] leading-5 text-ink-2">
        The model&apos;s estimates for this flight at other times on {departureInfo(flight).date}
        {result.model_used === 'weather' ? ', each with the forecast for that hour' : ', from flight history only'}.
        These are estimates, not a timetable, and they don&apos;t prove that changing the time would avoid a delay.
      </p>

      {problem ? (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <p className="text-[14px] leading-5">{problem}</p>
          <button type="button" onClick={() => setAttempt(attempt + 1)} className="button-main min-h-[2.5rem] px-3.5 text-[14px] font-medium">Try again</button>
        </div>
      ) : !day ? (
        <p role="status" className="mt-4 text-[14px] leading-5">Working out the other times…</p>
      ) : !matches ? (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <p className="text-[14px] leading-5">NOAA has published a newer forecast since this answer. Predict again to compare times.</p>
          <button type="button" onClick={onRefresh} className="button-main min-h-[2.5rem] px-3.5 text-[14px] font-medium">Predict again</button>
        </div>
      ) : (
        <>
          <div className="sticky top-0 z-10 bg-card pb-3 pt-4">
            <div className="flex gap-2">
              <Side title={`Your flight, ${clockTime(original.time)}`} estimate={original} />
              <Side title={picked ? `At ${clockTime(picked.time)}` : 'Another time'} estimate={picked} />
            </div>
            <div aria-live="polite" className="mt-2 flex min-h-[2.5rem] items-center justify-between gap-3">
              {picked && (
                <>
                  <p className="text-[14px] leading-[18px]">
                    {clockTime(picked.time)}: {difference(picked.delay_probability, original.delay_probability).toLowerCase()}
                    {picked.risk_level !== original.risk_level && `, ${picked.risk_level} instead of ${original.risk_level}`}
                  </p>
                  <button type="button" onClick={() => onUse(picked.time)} className="button-main min-h-[2.5rem] shrink-0 px-3.5 text-[14px] font-medium">
                    Predict {clockTime(picked.time)}
                  </button>
                </>
              )}
            </div>
          </div>

          <table className="w-full border-separate border-spacing-y-0.5 text-[14px] leading-[18px]">
            <caption className="sr-only">Estimated chance of a delay by departure time at {from}</caption>
            <thead className="sr-only">
              <tr><th scope="col">Departure</th><th scope="col">Chart</th><th scope="col">Delay chance</th><th scope="col">Risk level</th><th scope="col">Difference</th></tr>
            </thead>
            <tbody>
              {day.times.map((time) => (
                <Row key={time.time} time={time} original={original} picked={picked?.time === time.time} onPick={setPicked} />
              ))}
            </tbody>
          </table>
          <p className="mt-3 max-w-prose text-[13px] leading-[18px] text-ink-2">
            Only hours when {from} was in regular use in 2024.
            {missing && (result.model_used === 'weather'
              ? " “No estimate” means NOAA's forecast doesn't reach that hour yet. A guess without weather couldn't be compared fairly."
              : ' “No estimate” means a weather forecast already covers that hour, so it can’t be compared fairly with this answer. Predict that time on its own.')}
          </p>
        </>
      )}
    </DetailPanel>
  )
}
