import { airlineName, airport, code } from './flightInfo.js'
import { zonedTime } from './sphere.js'

const FIELDS = ['airline', 'origin', 'destination', 'scheduled_departure', 'tail_number']

const normal = (flight, field) => (field === 'scheduled_departure' ? flight[field] : code(flight[field]))

export const sameFlight = (a, b) => FIELDS.every((field) => normal(a, field) === normal(b, field))

// What stops a flight from being predicted, by field. The API checks the same things.
export function checkFlight(flight, now = Date.now()) {
  const problems = {}
  const [from, to] = [airport(flight.origin), airport(flight.destination)]

  if (!code(flight.airline)) problems.airline = 'Choose an airline.'
  else if (!airlineName(flight.airline)) problems.airline = 'Choose an airline from the list.'

  if (!code(flight.origin)) problems.origin = 'Choose where the flight leaves from.'
  else if (!from) problems.origin = 'Choose an origin from the list. It covers US airports only.'

  if (!code(flight.destination)) problems.destination = 'Choose where the flight lands.'
  else if (!to) problems.destination = 'Choose a destination from the list. It covers US airports only.'
  else if (from?.name === to.name) problems.destination = 'Origin and destination are the same airport.'

  if (!/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(flight.scheduled_departure)) {
    problems.scheduled_departure = 'Enter the full departure date and time.'
  }
  else if (from && zonedTime(flight.scheduled_departure, from.zone) < Math.floor(now / 60000) * 60000) {
    problems.scheduled_departure = 'This departure time has already passed.'
  }
  return problems
}

// The flight with anything we don't recognise left out, for the ticket and the map
export const recognised = (flight) => ({
  ...flight,
  airline: airlineName(flight.airline) ? flight.airline : '',
  origin: airport(flight.origin) ? flight.origin : '',
  destination: airport(flight.destination) ? flight.destination : '',
})
