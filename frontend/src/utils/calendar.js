// Plain date helpers for the departure picker. Dates are 'YYYY-MM-DD' strings.
const toDate = (iso) => new Date(`${iso}T00:00:00Z`)
const toIso = (date) => date.toISOString().slice(0, 10)

export const addDays = (iso, days) => {
  const date = toDate(iso)
  date.setUTCDate(date.getUTCDate() + days)
  return toIso(date)
}

// Keeps the day of the month where it can: 31 January + 1 month is 28 or 29 February
export const addMonths = (iso, months) => {
  const date = toDate(iso)
  const day = date.getUTCDate()
  date.setUTCDate(1)
  date.setUTCMonth(date.getUTCMonth() + months)
  const last = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 0)).getUTCDate()
  date.setUTCDate(Math.min(day, last))
  return toIso(date)
}

// Weeks of a month, Sunday first, with null for the blanks around it
export const monthWeeks = (iso) => {
  const first = `${iso.slice(0, 7)}-01`
  const days = []
  for (let day = first; day.slice(0, 7) === first.slice(0, 7); day = addDays(day, 1)) days.push(day)
  const cells = [...Array(toDate(first).getUTCDay()).fill(null), ...days]
  while (cells.length % 7) cells.push(null)
  return Array.from({ length: cells.length / 7 }, (_, i) => cells.slice(i * 7, i * 7 + 7))
}

// Today's date where the flight leaves from; the viewer's own if that isn't known yet
export const todayIn = (zone, now = new Date()) =>
  new Intl.DateTimeFormat('en-CA', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(now)

export const formatDate = (iso, options) =>
  new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(toDate(iso))

// What the departure field shows, in the same style as the rest of the page
export const formatDeparture = (date, time) => {
  if (!date && !time) return 'Choose date and time'
  const day = date ? formatDate(date, { month: 'short', day: 'numeric', year: 'numeric' }) : 'choose a date'
  const clock = time
    ? new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', hour: 'numeric', minute: '2-digit' })
        .format(new Date(`1970-01-01T${time}:00Z`))
    : 'choose a time'
  return `${day}, ${clock}`
}
