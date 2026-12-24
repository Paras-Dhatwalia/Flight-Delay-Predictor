import { useEffect, useRef, useState } from 'react'
import { addDays, addMonths, formatDate, formatDeparture, monthWeeks, todayIn } from '../utils/calendar'
import { FIELD, FIELD_BOX, FieldLabel } from './Field'

const KEYS = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }
const FOCUS = 'focus:outline-none focus-visible:ring-2 focus-visible:ring-focus'

// Date and time of departure. The value is 'YYYY-MM-DDTHH:mm' once both are picked. Until then
// the missing half is left empty, and nothing is filled in for the user.
// The calendar opens across the whole form, so it must sit in a `relative` container.
export default function DateTimeField({ label, note, id, required, value, zone, problem, onPick }) {
  const [date = '', time = ''] = value.split('T')
  const today = todayIn(zone)
  const [open, setOpen] = useState(false)
  const [cursor, setCursor] = useState(date || today) // the day the keyboard is on
  const root = useRef(null)
  const trigger = useRef(null)
  const panel = useRef(null)
  const moveFocus = useRef(false)

  useEffect(() => {
    if (!open) return
    panel.current.scrollIntoView({ block: 'nearest' })
    const outside = (e) => !root.current.contains(e.target) && setOpen(false)
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open])

  useEffect(() => {
    if (open && moveFocus.current) panel.current.querySelector(`[data-day="${cursor}"]`)?.focus()
    moveFocus.current = false
  }, [open, cursor])

  const toggle = () => {
    if (!open) {
      setCursor(date > today ? date : today)
      moveFocus.current = true
    }
    setOpen(!open)
  }

  const close = () => {
    setOpen(false)
    trigger.current.focus()
  }

  const pickDay = (day) => {
    setCursor(day)
    onPick(`${day}T${time}`)
  }

  const goTo = (day, focus) => {
    moveFocus.current = focus
    setCursor(day < today ? today : day)
  }

  const onGridKeyDown = (e) => {
    const next =
      e.key in KEYS ? addDays(cursor, KEYS[e.key])
      : e.key === 'PageUp' ? addMonths(cursor, -1)
      : e.key === 'PageDown' ? addMonths(cursor, 1)
      : null
    if (next) {
      e.preventDefault()
      goTo(next, true)
    }
  }

  const describedBy = [note && `${id}-note`, problem && `${id}-problem`].filter(Boolean).join(' ')
  const arrow = `button-quiet flex h-9 w-9 items-center justify-center text-lg ${FOCUS}`

  return (
    <div
      ref={root}
      onKeyDown={(e) => open && e.key === 'Escape' && (e.stopPropagation(), close())}
      onBlur={(e) => e.relatedTarget && !root.current.contains(e.relatedTarget) && setOpen(false)}
    >
      <div className={`${FIELD_BOX} ${problem ? 'field-problem' : ''}`}>
        <FieldLabel id={`${id}-label`} htmlFor={id} required={required} note={note && <span id={`${id}-note`} className="truncate xl:short:sr-only">{note}</span>}>{label}</FieldLabel>
        <button
          ref={trigger}
          id={id}
          type="button"
          onClick={toggle}
          // A plain button can't be marked invalid, so this is the date picker's combobox pattern
          role="combobox"
          aria-labelledby={`${id}-label ${id}-value`}
          aria-haspopup="dialog"
          aria-controls={open ? `${id}-dialog` : undefined}
          aria-required={required}
          aria-invalid={Boolean(problem)}
          aria-expanded={open}
          aria-describedby={describedBy || undefined}
          className={`${FIELD} h-14 truncate text-left text-base font-medium tracking-[-0.01em] xl:short:text-[13.5px]`}
        >
          <span id={`${id}-value`} className={date || time ? '' : 'font-normal text-ink-3'}>
            {formatDeparture(date, time)}
          </span>
        </button>
      </div>

      {open && (
        <div
          ref={panel}
          id={`${id}-dialog`}
          role="dialog"
          aria-label={label}
          className="absolute inset-x-0 z-30 mx-auto mt-1 max-w-[22rem] rounded-2xl bg-card p-3 shadow-[inset_0_0_0_1px_rgb(var(--line)/0.18),0_16px_40px_rgb(0_0_0/0.35)]"
        >
          <div className="mb-2 flex items-center justify-between">
            <button type="button" aria-label="Previous month" disabled={cursor.slice(0, 7) <= today.slice(0, 7)} onClick={() => goTo(addMonths(cursor, -1))} className={arrow}>‹</button>
            <span aria-live="polite" className="text-[17px] font-medium tracking-[-0.03em]">
              {formatDate(cursor, { month: 'long', year: 'numeric' })}
            </span>
            <button type="button" aria-label="Next month" onClick={() => goTo(addMonths(cursor, 1))} className={arrow}>›</button>
          </div>

          <table role="grid" onKeyDown={onGridKeyDown} className="w-full table-fixed text-center">
            <thead>
              <tr className="text-[12px] text-ink-3">
                {['Su', 'Mo', 'Tu', 'We', 'Th', 'Fr', 'Sa'].map((day) => <th key={day} className="pb-1 font-medium">{day}</th>)}
              </tr>
            </thead>
            <tbody>
              {monthWeeks(cursor).map((week, i) => (
                <tr key={i}>
                  {week.map((day, j) => (
                    <td key={day || j} aria-selected={day === date} className="p-0.5">
                      {day && (
                        <button
                          type="button"
                          data-day={day}
                          tabIndex={day === cursor ? 0 : -1}
                          disabled={day < today}
                          onClick={() => pickDay(day)}
                          aria-label={formatDate(day, { weekday: 'long', day: 'numeric', month: 'long' })}
                          aria-current={day === today ? 'date' : undefined}
                          className={`h-9 w-full rounded-lg text-[14px] font-medium tabular-nums transition-colors disabled:pointer-events-none disabled:opacity-30 ${FOCUS} ${
                            day === date ? 'bg-lime text-night' : 'hover:bg-raised'
                          } ${day === today && day !== date ? 'shadow-[inset_0_0_0_1.5px_rgb(var(--line)/0.6)]' : ''}`}
                        >
                          {Number(day.slice(8))}
                        </button>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>

          <div className="mt-2 flex items-center gap-2">
            <label className="flex flex-1 items-center justify-between gap-2 rounded-[10px] bg-well px-3 text-[12px] text-ink-2 focus-within:shadow-[inset_0_0_0_2px_rgb(var(--focus))]">
              Time
              <input
                type="time"
                value={time}
                onChange={(e) => onPick(date || e.target.value ? `${date}T${e.target.value}` : '')}
                onKeyDown={(e) => e.key === 'Enter' && (e.preventDefault(), close())}
                className="h-10 bg-transparent text-base font-medium text-ink focus:outline-none"
              />
            </label>
            <button type="button" onClick={close} className={`button-main h-10 px-4 text-[14px] font-medium ${FOCUS}`}>Done</button>
          </div>
        </div>
      )}
    </div>
  )
}
