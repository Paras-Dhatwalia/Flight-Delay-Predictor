import { clockTime, code, departureInfo } from '../utils/flightInfo'

// Says which flight the answer below is for, once the form no longer matches it
export default function StaleNotice({ flight, onPredict, onUndo }) {
  const { date } = departureInfo(flight)
  return (
    <div role="status" className="panel flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5 py-2.5 pl-4 pr-2.5">
      <p className="min-w-0 flex-1 basis-64 text-[14px] leading-[18px]">
        <span className="font-medium">You changed the flight.</span>{' '}
        The answer below is still for {code(flight.airline)} {code(flight.origin)} to {code(flight.destination)}, {date} at {clockTime(flight.scheduled_departure.slice(11))}.
      </p>
      <div className="flex gap-2">
        <button type="button" onClick={onUndo} className="button-quiet min-h-[2.5rem] px-3.5 text-[14px] font-medium">Undo changes</button>
        <button type="button" onClick={onPredict} className="button-main min-h-[2.5rem] px-3.5 text-[14px] font-medium">Predict again</button>
      </div>
    </div>
  )
}
