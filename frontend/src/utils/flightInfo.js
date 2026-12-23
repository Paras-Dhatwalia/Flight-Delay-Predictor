import { AIRPORTS, TIME_ZONES } from './airports'
import { AIRLINES, CITIES } from './places'
import { angleBetween, toVector, zonedTime } from './sphere'

const EARTH_MILES = 3958.8

export const code = (value) => (value ?? '').trim().toUpperCase()

export const airlineName = (value) => AIRLINES[code(value)]

// "Dallas, TX" and its position; null for codes we don't know
export function airport(value) {
  const name = code(value)
  const found = AIRPORTS[name]
  if (!found) return null
  return { name, city: CITIES[name], v: toVector(found), zone: TIME_ZONES[found[3]] }
}

// Some cities come as "Greensboro/High Point, NC": the first name is enough
export const shortCity = (city) => city?.replace(/,.*$/, '').split('/')[0]

export function distanceMiles(origin, destination) {
  const [from, to] = [airport(origin), airport(destination)]
  if (!from || !to || from.name === to.name) return null
  return Math.round(angleBetween(from.v, to.v) * EARTH_MILES)
}

// "CST (UTC −06:00)" at the given instant
export function zoneLabel(zone, time) {
  const at = new Date(time)
  const part = (style) =>
    new Intl.DateTimeFormat('en-US', { timeZone: zone, timeZoneName: style })
      .formatToParts(at)
      .find((p) => p.type === 'timeZoneName').value
  const offset = part('longOffset').replace('GMT', '').replace('-', '−') || '±00:00'
  const short = part('short')
  return /^GMT/.test(short) ? `UTC ${offset}` : `${short} (UTC ${offset})`
}

// The departure as entered, which is local time at the origin
export function departureInfo({ origin, scheduled_departure: local }) {
  const asUtc = Date.parse(`${local}Z`)
  if (!local || Number.isNaN(asUtc)) return { instant: Date.now() }
  const show = (options) => new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', ...options }).format(asUtc)
  return {
    instant: zonedTime(local, airport(origin)?.zone ?? 'America/New_York') ?? Date.now(),
    date: show({ weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' }),
    time: show({ hour: 'numeric', minute: '2-digit' }),
  }
}
