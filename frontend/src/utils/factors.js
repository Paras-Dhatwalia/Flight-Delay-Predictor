import { airlineShort, clockTime, code } from './flightInfo.js'

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

const percent = (v) => `${Math.round(v * 100)}%`
const late = (whose) => (v) => `About ${percent(v)} of ${whose} were late in 2024`
const minutes = (v) => `${Math.floor(v / 60)} h ${Math.round(v % 60)} min`

// A trace still counts to the model, so it is not shown as zero
const inches = (v, digits) => {
  const least = 10 ** -digits
  return v > 0 && v < least ? `Under ${least} in` : `${v.toFixed(digits)} in`
}
const possessive = (name) => `${name}${name.endsWith('s') ? "'" : "'s"}`

const WEATHER = {
  temp_f: (v) => `${Math.round(v)}°F`,
  wind_kt: (v) => `${Math.round(v)} kt`,
  gust_kt: (v) => `${Math.round(v)} kt`,
  thunder_pct: (v) => `${Math.round(v)}% chance`,
  precip_pct: (v) => `${Math.round(v)}% chance`,
  precip_in: (v) => inches(v, 2),
  snow_in: (v) => inches(v, 1),
  ceiling_100ft: (v) => (v >= 250 ? 'No cloud layer forecast' : `Cloud base at ${(v * 100).toLocaleString('en-US')} ft`),
  low_ceiling_pct: (v) => `${Math.round(v)}% chance`,
  low_visibility_pct: (v) => `${Math.round(v)}% chance`,
}

// What the model was told about this flight, in words
export function describeFactor(feature, value, flight) {
  const [from, to] = [code(flight.origin), code(flight.destination)]
  const airline = airlineShort(flight.airline)
  if (feature === 'aircraft_delay_rate' && value == null) return 'No tail number we recognise was given'
  if (value == null) return 'Not known for this flight'

  const network = feature.match(/^airline_network_(.+)$/)
  if (network) return `${WEATHER[network[1]](value)} on average across ${possessive(airline)} airports, in the 12 hours before departure`
  const weather = feature.match(/^(origin|dest)_(.+)$/)
  if (weather && WEATHER[weather[2]]) return `${WEATHER[weather[2]](value)} at ${weather[1] === 'origin' ? from : to}`

  const words = {
    departure_minute: (v) => `Leaves at ${clockTime(v)}`,
    arrival_minute: (v) => `Usually lands around ${clockTime(v)}`,
    day_of_week: (v) => DAYS[v - 1],
    month: (v) => MONTHS[v - 1],
    is_near_holiday: (v) => (v ? 'Within 2 days of a US federal holiday' : 'Not within 2 days of a US federal holiday'),
    distance_miles: (v) => `${Math.round(v).toLocaleString('en-US')} miles`,
    scheduled_minutes: (v) => `Usually scheduled to take ${minutes(v)}`,
    origin_hourly_flights: (v) => `About ${Math.round(v)} flights a day leave ${from} in this hour`,
    dest_hourly_flights: (v) => `About ${Math.round(v)} flights a day land at ${to} in this hour`,
    airline_delay_rate: late(`${airline} flights`),
    origin_delay_rate: late(`flights leaving ${from}`),
    dest_delay_rate: late(`flights landing at ${to}`),
    route_delay_rate: late(`${from} to ${to} flights`),
    aircraft_delay_rate: late("this aircraft's flights"),
    origin_hour_delay_rate: late(`flights leaving ${from} in this hour`),
    dest_hour_delay_rate: late(`flights landing at ${to} in this hour`),
    airline_hour_delay_rate: late(`${airline} flights leaving in this hour`),
    airline_origin_delay_rate: late(`${airline} flights leaving ${from}`),
    airline_route_delay_rate: late(`${airline} flights from ${from} to ${to}`),
  }
  return words[feature]?.(value) ?? String(value)
}

const GROUPS = [
  { name: 'Weather', holds: (f) => /^(origin|dest|airline_network)_/.test(f) && f.replace(/^(origin|dest|airline_network)_/, '') in WEATHER },
  { name: 'Airline and aircraft history', holds: (f) => /^(airline|aircraft)_.*rate$/.test(f) },
  { name: 'Airport and route history', holds: (f) => /_rate$/.test(f) },
  { name: 'Schedule and route', holds: () => true },
]

const sum = (factors) => factors.reduce((total, f) => total + f.impact, 0)

// The groups that pull hardest come first
export function groupFactors(factors) {
  const groups = GROUPS.map(({ name }) => ({ name, factors: [] }))
  for (const factor of factors) groups[GROUPS.findIndex((g) => g.holds(factor.feature))].factors.push(factor)
  return groups
    .filter((group) => group.factors.length)
    .map((group) => ({ ...group, impact: sum(group.factors) }))
    .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
}

// The strongest few, and one last bar for all others, so that the bars add up to the answer
export function strongest(factors, count = 5) {
  const rest = factors.slice(count)
  return {
    shown: factors.slice(0, count),
    rest: rest.length ? { count: rest.length, impact: sum(rest) } : null,
  }
}

// impact is a change in delay probability: 0.03 = +3 percentage points
export const points = (v, digits = 1) => {
  const size = Math.abs(v * 100).toFixed(digits)
  return `${Number(size) === 0 ? '' : v > 0 ? '+' : '−'}${size} pts`
}
