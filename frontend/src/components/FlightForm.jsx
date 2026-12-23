import { PlaneIcon } from './Icons'

const InputField = ({ label, id, required, code, className = '', ...props }) => (
  <div
    className={`flex min-w-0 flex-col justify-between rounded-[10px] bg-well px-2.5 pb-1.5 pt-2 transition-shadow duration-150 hover:shadow-[inset_0_0_0_1px_rgb(var(--line)/0.25)] focus-within:!shadow-[inset_0_0_0_2px_rgb(var(--focus))] ${className}`}
  >
    <label htmlFor={id} className="block text-[12px] leading-4 text-ink-2">
      {label}{required && '\u00a0*'}
    </label>
    <input
      id={id}
      required={required}
      {...props}
      className={`block w-full min-w-0 bg-transparent text-ink focus:outline-none ${
        code
          ? 'h-10 placeholder:text-ink-3/75 text-[27px] font-bold uppercase leading-none tracking-[-0.03em]'
          : 'h-8 placeholder:text-ink-3 text-base font-medium xl:text-[13.5px]'
      }`}
    />
  </div>
)

export default function FlightForm({ formData, onChange, onSubmit, loading }) {
  const field = (name) => ({ id: name, name, value: formData[name], onChange })

  return (
    <section data-feature="form" className="panel p-3.5">
      <h2 className="mb-2.5 text-[17px] font-bold leading-6 tracking-[-0.02em]">Flight Details</h2>
      <form onSubmit={onSubmit} noValidate>
        <div className="grid grid-cols-[102fr_115fr_139fr] gap-2">
          <InputField label="Airline Code" {...field('airline')} placeholder="AA" maxLength={3} required code />
          <InputField label="Origin Airport" {...field('origin')} placeholder="JFK" maxLength={4} required code />
          <InputField label="Destination Airport" {...field('destination')} placeholder="LAX" maxLength={4} required code />
          <div className="col-span-3 grid gap-2 sm:grid-cols-[1.35fr_1fr] md:grid-cols-1 xl:grid-cols-[1.35fr_1fr]">
            <InputField label="Scheduled Departure" type="datetime-local" {...field('scheduled_departure')} required />
            <InputField label="Tail Number (optional)" {...field('tail_number')} placeholder="N123AA" />
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="group mt-2 flex h-[3.25rem] w-full items-stretch overflow-hidden rounded-[10px] bg-ink text-card transition-transform duration-150 ease-out active:scale-[0.985] disabled:active:scale-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-card"
        >
          <span className="flex flex-1 items-center pl-4 text-[17px] font-bold tracking-[-0.02em]">
            {loading ? 'Predicting…' : 'Predict Delay'}
          </span>
          <span className="flex w-[3.25rem] items-center justify-center bg-lime text-night transition-[width] duration-300 ease-out group-hover:w-20">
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
