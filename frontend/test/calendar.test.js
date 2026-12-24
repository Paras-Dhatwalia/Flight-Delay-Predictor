import assert from 'node:assert/strict'
import { test } from 'node:test'
import { addDays, addMonths, formatDeparture, monthWeeks, todayIn } from '../src/utils/calendar.js'
import { checkFlight } from '../src/utils/flightCheck.js'

test('day and month steps cross year and month ends', () => {
  assert.equal(addDays('2026-12-31', 1), '2027-01-01')
  assert.equal(addMonths('2027-01-31', 1), '2027-02-28')
})

test('a month is laid out Sunday first', () => {
  const weeks = monthWeeks('2026-12-24')
  assert.equal(weeks[0][2], '2026-12-01')
  assert.ok(weeks.every((week) => week.length === 7))
  assert.equal(weeks.flat().filter(Boolean).length, 31)
})

test('today follows the origin time zone', () => {
  const now = new Date('2026-12-24T03:00:00Z')
  assert.equal(todayIn('America/New_York', now), '2026-12-23')
  assert.equal(todayIn('UTC', now), '2026-12-24')
})

test('a departure needs both a date and a time', () => {
  for (const scheduled_departure of ['', '2027-12-25T', 'T18:30']) {
    const flight = { airline: 'DL', origin: 'ATL', destination: 'LGA', scheduled_departure }
    assert.match(checkFlight(flight).scheduled_departure, /date and time/)
  }
})

test('the departure reads like the rest of the page', () => {
  assert.equal(formatDeparture('2026-12-25', '18:30'), 'Dec 25, 2026, 6:30 PM')
  assert.equal(formatDeparture('2026-12-25', ''), 'Dec 25, 2026, choose a time')
})
