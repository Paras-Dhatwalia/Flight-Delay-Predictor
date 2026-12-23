import { AIRPORTS } from './airports.js'
import { AIRLINES, AIRPORT_NAMES, CITIES } from './places.js'

// Airports come busiest first, so equal matches keep that order
const AIRPORT_OPTIONS = Object.keys(AIRPORTS).map((value) => ({ value, name: CITIES[value], detail: AIRPORT_NAMES[value] }))
const AIRLINE_OPTIONS = Object.entries(AIRLINES).map(([value, name]) => ({ value, name }))

const plain = (text) => text.trim().toLowerCase()

const startsAWord = (text, query) =>
  text.startsWith(query) || [' ', '/', '(', '-', "'"].some((gap) => text.includes(gap + query))

function rank({ value, name, detail = '' }, query) {
  if (plain(value) === query) return 0
  if (plain(name).startsWith(query)) return 1
  if (plain(value).startsWith(query)) return 2
  if (startsAWord(plain(name), query)) return 3
  return startsAWord(plain(detail), query) ? 4 : null
}

function search(options, text, limit) {
  const query = plain(text)
  if (!query) return options.slice(0, limit)
  return options
    .map((option) => ({ option, rank: rank(option, query) }))
    .filter((found) => found.rank !== null)
    .sort((a, b) => a.rank - b.rank)
    .slice(0, limit)
    .map((found) => found.option)
}

export const searchAirports = (text) => search(AIRPORT_OPTIONS, text, 8)
export const searchAirlines = (text) => search(AIRLINE_OPTIONS, text, 15)
