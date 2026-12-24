import { airport, shortCity } from '../utils/flightInfo'
import { searchAirlines, searchAirports } from '../utils/search'
import ComboField from './ComboField'
import DateTimeField from './DateTimeField'
import { Field, Problems } from './Field'
import { PlaneIcon, SwapIcon } from './Icons'

export default function FlightForm({ formData, problems, onChange, onSwap, onSubmit, loading }) {
  const field = (name) => ({ id: name, name, value: formData[name], problem: problems[name], onChange: (e) => onChange(name, e.target.value) })
  const combo = (name) => ({ id: name, value: formData[name], problem: problems[name], onPick: (value) => onChange(name, value) })
  const from = airport(formData.origin)

  return (
    <section data-feature="form" className="panel h-full p-3.5">
      <div className="mb-2.5 flex items-center justify-between gap-3">
        <h2 className="text-[19px] font-medium leading-6 tracking-[-0.03em]">Flight Details</h2>
        <button
          type="button"
          onClick={onSwap}
          disabled={!formData.origin && !formData.destination}
          className="button-quiet -my-1 flex min-h-[2.25rem] items-center gap-2 px-3 text-[13px] font-medium"
        >
          <SwapIcon />
          Swap airports
        </button>
      </div>
      <form onSubmit={onSubmit} noValidate>
        <div className="relative grid grid-cols-2 gap-2 sm:grid-cols-[102fr_115fr_139fr] md:grid-cols-2 lg:grid-cols-[102fr_115fr_139fr]">
          <ComboField label="Airline Code" {...combo('airline')} search={searchAirlines} placeholder="AA" required className="col-span-2 sm:col-span-1 md:col-span-2 lg:col-span-1" />
          <ComboField label="Origin Airport" {...combo('origin')} search={searchAirports} placeholder="JFK" required />
          <ComboField label="Destination Airport" {...combo('destination')} search={searchAirports} placeholder="LAX" required />
          <Problems fields={['airline', 'origin', 'destination']} problems={problems} />
          <div className="col-span-full grid grid-cols-1 gap-2 xl:short:grid-cols-[1.35fr_1fr]">
            <DateTimeField
              label="Scheduled Departure"
              note={from && `${shortCity(from.city)} time`}
              zone={from?.zone}
              id="scheduled_departure"
              value={formData.scheduled_departure}
              problem={problems.scheduled_departure}
              onPick={(value) => onChange('scheduled_departure', value)}
              required
            />
            <Field label="Tail Number (optional)" {...field('tail_number')} placeholder="N123AA" autoComplete="off" />
          </div>
          <Problems fields={['scheduled_departure', 'tail_number']} problems={problems} />
        </div>

        <button
          type="submit"
          disabled={loading}
          className="group mt-2.5 flex h-[3.375rem] w-full items-stretch overflow-hidden rounded-[10px] bg-lime text-night transition-transform duration-150 ease-out active:scale-[0.985] disabled:active:scale-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-ink focus-visible:ring-offset-2 focus-visible:ring-offset-card"
        >
          <span className="flex flex-1 items-center pl-4 text-[19px] font-medium tracking-[-0.03em]">
            {loading ? 'Predicting…' : 'Predict Delay'}
          </span>
          <span className="flex w-[3.375rem] items-center justify-center bg-night text-lime transition-[width] duration-300 ease-out group-hover:w-20">
            {loading ? (
              <svg className="h-5 w-5 animate-spin motion-reduce:animate-none" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                <circle className="opacity-25" cx="12" cy="12" r="9" stroke="currentColor" strokeWidth="4" />
                <path d="M12 3a9 9 0 0 1 9 9" stroke="currentColor" strokeWidth="4" />
              </svg>
            ) : (
              <PlaneIcon className="h-6 w-6 rotate-90" />
            )}
          </span>
        </button>
      </form>
    </section>
  )
}
