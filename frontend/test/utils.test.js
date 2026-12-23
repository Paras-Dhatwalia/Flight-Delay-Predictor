import assert from 'node:assert/strict'
import test from 'node:test'
import { describeFactor, groupFactors, points, strongest } from '../src/utils/factors.js'
import { FEATURE_LABELS } from '../src/utils/featureLabels.js'
import { checkFlight, recognised, sameFlight } from '../src/utils/flightCheck.js'
import { searchAirlines, searchAirports } from '../src/utils/search.js'

const FLIGHT = { airline: 'UA', origin: 'ORD', destination: 'EWR', scheduled_departure: '2026-12-24T18:30', tail_number: '' }
const NOW = Date.parse('2026-12-23T12:00Z')
const codes = (options) => options.map((o) => o.value)

test('airports are found by code, city, part of a name and state', () => {
  assert.equal(codes(searchAirports('ord'))[0], 'ORD')
  assert.deepEqual(codes(searchAirports('chicago')).slice(0, 2), ['ORD', 'MDW'])
  assert.ok(codes(searchAirports('fort worth')).includes('DFW'))
  assert.ok(codes(searchAirports('tx')).includes('DFW'))
  assert.equal(codes(searchAirports('o\'hare'))[0], 'ORD')
  assert.deepEqual(searchAirports('zzz'), [])
  assert.equal(codes(searchAirports('st. l'))[0], 'STL')
  assert.deepEqual(searchAirports('['), [])
})

test('a code wins over cities that start with the same letters', () => {
  assert.equal(codes(searchAirports('san'))[0], 'SAN')
})

test('airlines are found by code and name', () => {
  assert.deepEqual(codes(searchAirlines('united')), ['UA'])
  assert.equal(searchAirlines('').length, 15)
})

test('a complete flight has no problems', () => {
  assert.deepEqual(checkFlight(FLIGHT, NOW), {})
})

test('each problem is reported on its own field', () => {
  assert.deepEqual(Object.keys(checkFlight({ airline: '', origin: '', destination: '', scheduled_departure: '' }, NOW)),
    ['airline', 'origin', 'destination', 'scheduled_departure'])
  assert.match(checkFlight({ ...FLIGHT, origin: 'ZZZ' }, NOW).origin, /from the list/)
  assert.match(checkFlight({ ...FLIGHT, airline: 'QQ' }, NOW).airline, /from the list/)
  assert.match(checkFlight({ ...FLIGHT, destination: 'ord' }, NOW).destination, /same airport/)
})

test('a departure is judged by the clock at its origin', () => {
  const at = (origin) => checkFlight({ ...FLIGHT, origin, destination: 'DEN', scheduled_departure: '2026-12-23T06:30' }, NOW)
  assert.match(at('JFK').scheduled_departure, /already passed/) // 7:00 AM in New York
  assert.deepEqual(at('ORD'), {}) // 6:00 AM in Chicago
})

test('flights match whatever the letter case, and differ in any field', () => {
  assert.ok(sameFlight(FLIGHT, { ...FLIGHT, origin: ' ord' }))
  for (const change of [{ airline: 'AA' }, { scheduled_departure: '2026-12-24T19:30' }, { tail_number: 'N1' }]) {
    assert.ok(!sameFlight(FLIGHT, { ...FLIGHT, ...change }))
  }
})

test('half-typed names never reach the ticket or the map', () => {
  assert.equal(recognised({ ...FLIGHT, origin: 'chica' }).origin, '')
  assert.equal(recognised(FLIGHT).origin, 'ORD')
})

test('the bars add up to the whole', () => {
  const factors = [0.3, -0.2, 0.1, 0.05, 0.04, 0.03, -0.01].map((impact, i) => ({ feature: `f${i}`, impact }))
  const { shown, rest } = strongest(factors)
  const total = shown.reduce((t, f) => t + f.impact, 0) + rest.impact
  assert.ok(Math.abs(total - 0.31) < 1e-9)
  assert.equal(rest.count, 2)
})

test('every factor has a group and a description', () => {
  const factors = Object.keys(FEATURE_LABELS).map((feature) => ({ feature, impact: 0.01 }))
  const groups = Object.fromEntries(groupFactors(factors).map((g) => [g.name, g.factors.length]))
  assert.deepEqual(groups, {
    'Weather': 24, 'Schedule and route': 9, 'Airport and route history': 5, 'Airline and aircraft history': 5,
  })
  for (const { feature } of factors) {
    const words = describeFactor(feature, 1, FLIGHT)
    assert.ok(words.length > 2 && !/undefined|NaN/.test(words), `${feature}: ${words}`)
  }
})

test('points never show a signed zero', () => {
  assert.equal(points(0.0001), '0.0 pts')
  assert.equal(points(-0.066), '−6.6 pts')
})
