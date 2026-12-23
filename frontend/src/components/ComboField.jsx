import { useEffect, useId, useRef, useState } from 'react'
import { FIELD, FIELD_BOX, FieldLabel } from './Field'

// A text field that suggests options while you type. Typing a code works without the list.
// The list opens across the whole form, so it must sit in a `relative` container.
export default function ComboField({ label, id, required, value, onPick, search, placeholder, problem, className = '' }) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(-1)
  const listId = useId()
  const listRef = useRef(null)
  const options = open ? search(value) : []
  const typed = value.trim() !== ''

  useEffect(() => {
    listRef.current?.children[active]?.scrollIntoView?.({ block: 'nearest' })
  }, [active])

  const change = (e) => {
    onPick(e.target.value)
    const found = search(e.target.value)
    const complete = found.length === 1 && found[0].value === e.target.value.trim().toUpperCase()
    setOpen(!complete)
    setActive(e.target.value.trim() ? 0 : -1)
  }

  const pick = (option) => {
    onPick(option.value)
    setOpen(false)
  }

  const onKeyDown = (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      const down = e.key === 'ArrowDown'
      if (!open) {
        setOpen(true)
        setActive(0)
      } else if (options.length) {
        setActive((active + (down ? 1 : -1) + options.length) % options.length)
      }
    } else if (e.key === 'Enter' && options[active]) {
      e.preventDefault()
      pick(options[active])
    } else if (e.key === 'Escape' && open) {
      e.stopPropagation()
      setOpen(false)
    }
  }

  // Leaving with only one option left means that one
  const onBlur = () => {
    if (open && typed && options.length === 1) onPick(options[0].value)
    setOpen(false)
  }

  return (
    <div className={`min-w-0 ${className}`}>
      <div className={`${FIELD_BOX} ${problem ? 'field-problem' : ''}`}>
        <FieldLabel htmlFor={id} required={required}>{label}</FieldLabel>
        <input
          id={id}
          name={id}
          value={value}
          required={required}
          placeholder={placeholder}
          role="combobox"
          aria-autocomplete="list"
          aria-expanded={open && options.length > 0}
          aria-controls={listId}
          aria-activedescendant={open && options[active] ? `${listId}-${active}` : undefined}
          aria-invalid={Boolean(problem)}
          aria-describedby={problem ? `${id}-problem` : undefined}
          autoComplete="off"
          autoCorrect="off"
          spellCheck="false"
          onChange={change}
          onClick={() => setOpen(true)}
          onKeyDown={onKeyDown}
          onBlur={onBlur}
          className={`${FIELD} h-[70px] ${
            value.trim().length > 3
              ? 'text-[17px] font-medium tracking-[-0.02em]'
              : 'text-[31px] font-medium uppercase leading-none tracking-[-0.045em] placeholder:text-ink-3/60'
          }`}
        />
      </div>

      <ul
        ref={listRef}
        id={listId}
        role="listbox"
        aria-label={label}
        hidden={!open || !options.length}
        className="absolute inset-x-0 z-30 mt-1 max-h-[15.5rem] overflow-y-auto rounded-[10px] bg-card p-1 shadow-[inset_0_0_0_1px_rgb(var(--line)/0.18),0_16px_40px_rgb(0_0_0/0.35)]"
      >
        {options.map((option, i) => (
          <li
            key={option.value}
            id={`${listId}-${i}`}
            role="option"
            aria-selected={i === active}
            // Keeps the focus in the field, so the click arrives before the list closes
            onMouseDown={(e) => e.preventDefault()}
            onMouseMove={() => i !== active && setActive(i)}
            onClick={() => pick(option)}
            className={`flex min-h-[2.75rem] cursor-pointer items-center gap-3 rounded-lg px-2.5 py-1.5 ${i === active ? 'bg-raised' : ''}`}
          >
            <span className="w-11 shrink-0 text-[17px] font-medium tracking-[-0.03em]">{option.value}</span>
            <span className="min-w-0">
              <span className="block truncate text-[14px] font-medium leading-[18px]">{option.name}</span>
              {option.detail && <span className="block truncate text-[12px] leading-4 text-ink-2">{option.detail}</span>}
            </span>
          </li>
        ))}
      </ul>
      {open && typed && !options.length && (
        <p className="absolute inset-x-0 z-30 mt-1 rounded-[10px] bg-card px-3.5 py-3 text-[13px] leading-[18px] shadow-[inset_0_0_0_1px_rgb(var(--line)/0.18),0_16px_40px_rgb(0_0_0/0.35)]">
          Nothing matches “{value.trim()}”.
        </p>
      )}
    </div>
  )
}
