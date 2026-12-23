import { airlineName, airport, code, departureInfo, distanceMiles, shortCity, zoneLabel } from '../utils/flightInfo'
import { angleBetween, sunPosition, toVector } from '../utils/sphere'
import { PlaneIcon } from './Icons'
import { AIRPORTS } from '../utils/airports'
import { PlaneMosaic, Tile, TileText } from './Pattern'

// Before anything is typed the card spells out the busiest airports in tiles, three to a row
const BUSIEST = Object.keys(AIRPORTS).slice(0, 24).join('').match(/.{9}/g)

// Rough letter widths, so that MDW and SWF get as much room as ORD
const WIDTHS = { W: 1, M: 0.9, I: 0.3, J: 0.55, L: 0.55, E: 0.6, F: 0.58, O: 0.78, Q: 0.78, G: 0.76 }
const codeSize = (name) => `min(72px, ${(87 / [...name].reduce((sum, c) => sum + (WIDTHS[c] ?? 0.68), 0)).toFixed(1)}cqi)`

// Same colours as this airport's state on the map and its column in the weather
function End({ label, value, color, instant, turn, compact }) {
  const name = code(value)
  const found = airport(value)
  return (
    <div className={`relative flex ${compact ? 'h-[7.25rem] md:h-36' : 'h-36'} [container-type:inline-size] flex-col justify-between overflow-hidden px-3 pb-3 pt-3 xl:h-auto xl:min-h-[6.75rem] xl:short:py-2 text-center text-night ${color}`}>
      {name ? (
        <>
          <p className="flex min-h-[3.25rem] xl:short:min-h-[3rem] flex-1 items-center justify-center font-medium leading-none tracking-[-0.055em]" style={{ fontSize: codeSize(name) }}>{name}</p>
          <div>
            <p className="truncate text-[15px] font-medium leading-5">{found && shortCity(found.city)}</p>
            <p className="text-[12px] leading-4">{found && zoneLabel(found.zone, instant)}</p>
          </div>
        </>
      ) : (
        <>
          <Tile name="quarter" turn={turn} className="absolute inset-0 h-full w-full" fill="fill-night/10" />
          <p className="relative mt-auto text-[15px] font-medium leading-5">{label}</p>
        </>
      )}
    </div>
  )
}

const Fact = ({ children, color }) => (
  <div className="flex min-h-[2.75rem] xl:short:min-h-[2.125rem] items-center gap-2.5 bg-card px-3 py-1.5">
    <span className={`h-4 w-[3px] shrink-0 ${children ? color : 'bg-line/15'}`} />
    <span className="min-w-0 text-[14px] font-medium leading-[18px]">{children || '–'}</span>
  </div>
)

export default function FlightCard({ flight, compact, onEdit }) {
  const { airline = '', origin = '', destination = '' } = flight ?? {}

  if (![airline, origin, destination].some(code)) {
    return (
      <section data-feature="flight" className="panel flex flex-col overflow-hidden" aria-hidden="true">
        <PlaneMosaic className="aspect-[9/4] shrink-0" />
        <div className="relative min-h-[10rem] flex-1 xl:short:min-h-[4rem]">
          <TileText rows={BUSIEST} className="absolute inset-0 h-full w-full" />
        </div>
      </section>
    )
  }

  const { instant, date, time } = departureInfo({ origin, scheduled_departure: flight?.scheduled_departure })
  const miles = distanceMiles(origin, destination)
  const from = airport(origin)
  const sun = sunPosition(instant)
  const night = Boolean(from && date) && angleBetween(from.v, toVector([sun.lat, sun.lon])) > Math.PI / 2

  return (
    <section data-feature="flight" className="panel flex flex-col overflow-hidden">
      <div className="relative shrink-0">
        <PlaneMosaic night={night} className={`${compact ? 'aspect-[9/2]' : 'aspect-[3/1]'} md:aspect-[9/4] xl:short:aspect-[9/2]`} />
        {onEdit && (
          <button type="button" onClick={onEdit} className="button-main absolute right-2 top-2 min-h-[2.5rem] px-3.5 text-[14px] font-medium xl:hidden">
            Edit flight
          </button>
        )}
      </div>
      <div className="relative grid flex-1 grid-cols-2">
        <End compact={compact} label="Origin" value={origin} color="bg-sky" instant={instant} turn={2} />
        <End compact={compact} label="Destination" value={destination} color="bg-sage" instant={instant} turn={3} />
        <span className="absolute bottom-3 left-1/2 flex h-10 w-10 -translate-x-1/2 items-center justify-center rounded-full bg-night text-white">
          <PlaneIcon className="h-5 w-5 rotate-90" />
        </span>
      </div>
      <div className="grid grid-cols-2 gap-px bg-line/10">
        <Fact color="bg-sky">{date}</Fact>
        <Fact color="bg-sage">{time}</Fact>
        <Fact color="bg-coral">{airlineName(airline) ?? code(airline)}</Fact>
        <Fact color="bg-orange">{miles && `${miles.toLocaleString('en-US')} mi`}</Fact>
      </div>
    </section>
  )
}
