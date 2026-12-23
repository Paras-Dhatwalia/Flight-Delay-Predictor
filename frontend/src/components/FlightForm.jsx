import { PlaneIcon } from './Icons'

const Field = ({ label, id, required, code, className = '', ...props }) => (
  <div
    className={`relative min-w-0 rounded-[10px] bg-well transition-shadow duration-150 hover:shadow-[inset_0_0_0_1px_rgb(var(--line)/0.25)] focus-within:!shadow-[inset_0_0_0_2px_rgb(var(--focus))] ${className}`}
  >
    <label htmlFor={id} className="pointer-events-none absolute inset-x-2.5 top-2 truncate text-[12px] leading-4 text-ink-2 [@media(max-width:359px)]:text-[11px] [@media(max-width:359px)]:tracking-[-0.03em]">
      {label}{required && '\u00a0*'}
    </label>
    <input
      id={id}
      required={required}
      {...props}
      className={`block w-full min-w-0 rounded-[10px] bg-transparent px-2.5 pb-1 pt-6 text-ink focus:outline-none ${
        code
          ? 'h-[70px] text-[31px] font-medium uppercase leading-none tracking-[-0.045em] placeholder:text-ink-3/75'
          : 'h-14 text-base font-medium tracking-[-0.01em] placeholder:text-ink-3 xl:short:text-[13.5px]'
      }`}
    />
  </div>
)

export default function FlightForm({ formData, onChange, onSubmit, loading }) {
  const field = (name) => ({ id: name, name, value: formData[name], onChange })

  return (
    <section data-feature="form" className="panel h-full p-3.5">
      <h2 className="mb-2.5 text-[19px] font-medium leading-6 tracking-[-0.03em]">Flight Details</h2>
      <form onSubmit={onSubmit} noValidate>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-[102fr_115fr_139fr] md:grid-cols-2 lg:grid-cols-[102fr_115fr_139fr]">
          <Field label="Airline Code" {...field('airline')} placeholder="AA" maxLength={3} required code className="col-span-2 sm:col-span-1 md:col-span-2 lg:col-span-1" />
          <Field label="Origin Airport" {...field('origin')} placeholder="JFK" maxLength={4} required code />
          <Field label="Destination Airport" {...field('destination')} placeholder="LAX" maxLength={4} required code />
          <div className="col-span-full grid grid-cols-1 gap-2 xl:short:grid-cols-[1.35fr_1fr]">
            <Field label="Scheduled Departure" type="datetime-local" {...field('scheduled_departure')} required />
            <Field label="Tail Number (optional)" {...field('tail_number')} placeholder="N123AA" />
          </div>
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
