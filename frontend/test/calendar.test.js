import assert from 'node:assert/strict'
import { test } from 'node:test'
import { addDays, addMonths, monthWeeks, todayIn } from '../src/utils/calendar.js'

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
