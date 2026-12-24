export const FIELD_BOX =
  'relative min-w-0 rounded-[10px] bg-well transition-shadow duration-150 hover:shadow-[inset_0_0_0_1px_rgb(var(--line)/0.25)] focus-within:!shadow-[inset_0_0_0_2px_rgb(var(--focus))]'

export const FIELD =
  'block w-full min-w-0 rounded-[10px] bg-transparent px-2.5 pb-1 pt-6 text-ink placeholder:font-normal focus:outline-none'

export const FieldLabel = ({ id, htmlFor, required, note, children }) => (
  <span className="pointer-events-none absolute inset-x-2.5 top-2 flex justify-between gap-2 text-[12px] leading-4 text-ink-2 [@media(max-width:359px)]:text-[11px] [@media(max-width:359px)]:tracking-[-0.03em]">
    <label id={id} htmlFor={htmlFor} className="truncate">
      {children}{required && '\u00a0*'}
    </label>
    {note}
  </span>
)

export function Field({ label, note, id, required, problem, ...props }) {
  return (
    <div className={`${FIELD_BOX} ${problem ? 'field-problem' : ''}`}>
      <FieldLabel htmlFor={id} required={required} note={note && <span id={`${id}-note`} className="truncate xl:short:sr-only">{note}</span>}>{label}</FieldLabel>
      <input
        id={id}
        required={required}
        aria-invalid={Boolean(problem)}
        aria-describedby={[note && `${id}-note`, problem && `${id}-problem`].filter(Boolean).join(' ') || undefined}
        {...props}
        className={`${FIELD} h-14 text-base font-medium tracking-[-0.01em] placeholder:text-ink-3/80 xl:short:text-[13.5px]`}
      />
    </div>
  )
}

// One line per field that needs correcting, under the row the field is in
export const Problems = ({ fields, problems }) => {
  const found = fields.filter((field) => problems[field])
  return found.length > 0 && (
    <ul className="col-span-full space-y-1 rounded-[10px] bg-coral px-3 py-2 text-[13px] font-medium leading-[17px] text-night">
      {found.map((field) => <li key={field} id={`${field}-problem`}>{problems[field]}</li>)}
    </ul>
  )
}
