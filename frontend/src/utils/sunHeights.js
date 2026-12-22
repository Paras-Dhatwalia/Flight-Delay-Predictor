import { AIRPORTS, TIME_ZONES } from './airports'
import { angleBetween, sunPosition, toVector, zonedTime } from './sphere'

const MIDDAY = 0.7
const code = (value) => value.trim().toUpperCase()

// Height of the sun (sine of its angle above the horizon) at departure and at
// roughly the time of arrival. Only used to paint the weather panels.
export function sunHeights({ origin, destination, scheduled_departure }) {
  const from = AIRPORTS[code(origin)]
  const to = AIRPORTS[code(destination)]
  const departure = from && zonedTime(scheduled_departure, TIME_ZONES[from[3]])
  if (!departure) return { origin: MIDDAY, destination: MIDDAY }

  const height = (airport, time) => {
    const sun = sunPosition(time)
    return Math.cos(angleBetween(toVector(airport), toVector([sun.lat, sun.lon])))
  }
  const hours = to ? 0.6 + (angleBetween(toVector(from), toVector(to)) * 6371) / 800 : 0
  return {
    origin: height(from, departure),
    destination: to ? height(to, departure + hours * 3600000) : MIDDAY,
  }
}
