import { AIRPORTS, TIME_ZONES } from './airports.js'
import { AIRLINES, CITIES } from './places.js'
import { angleBetween, toVector, zonedTime } from './sphere.js'

const EARTH_MILES = 3958.8

export const code = (value) => (value ?? '').trim().toUpperCase()

export const airlineName = (value) => AIRLINES[code(value)]

// "SkyWest Airlines (regional)" is too long for a sentence
export const airlineShort = (value) => (airlineName(value) ?? code(value)).replace(/ \(.*$/, '')

// Minutes after midnight, or "HH:MM", as "6:30 PM"
export function clockTime(time) {
  const [hour, minute] = typeof time === 'string'
    ? time.split(':').map(Number)
    : [Math.floor(time / 60), Math.round(time % 60)]
  return `${hour % 12 || 12}:${String(minute).padStart(2, '0')} ${hour < 12 ? 'AM' : 'PM'}`
}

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

// When a forecast came out, by the clock at the origin: "Dec 22 at 6:00 PM CST"
export function issuedAt(issued, origin) {
  const show = (options) =>
    new Intl.DateTimeFormat('en-US', { timeZone: airport(origin)?.zone ?? 'UTC', ...options }).format(new Date(issued))
  return `${show({ month: 'short', day: 'numeric' })} at ${show({ hour: 'numeric', minute: '2-digit', timeZoneName: 'short' })}`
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
