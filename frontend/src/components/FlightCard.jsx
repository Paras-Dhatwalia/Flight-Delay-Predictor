import { airlineName, airport, code, departureInfo, distanceMiles, shortCity, zoneLabel } from '../utils/flightInfo'
import { angleBetween, sunPosition, toVector } from '../utils/sphere'
import { PlaneIcon } from './Icons'
import { PlaneMosaic, Tile } from './Pattern'

// Rough letter widths, so that MDW and SWF get as much room as ORD
const WIDTHS = { W: 1, M: 0.9, I: 0.3, J: 0.55, L: 0.55, E: 0.6, F: 0.58, O: 0.78, Q: 0.78, G: 0.76 }
const codeSize = (name) => `min(72px, ${(87 / [...name].reduce((sum, c) => sum + (WIDTHS[c] ?? 0.68), 0)).toFixed(1)}cqi)`

// Same colours as this airport's state on the map and its column in the weather
function End({ value, color, instant, turn }) {
  const name = code(value)
  const found = airport(value)
  return (
    <div className={`relative flex h-36 [container-type:inline-size] flex-col justify-between overflow-hidden px-3 pb-3 pt-3 xl:h-auto xl:min-h-[8.25rem] text-center text-night ${color}`}>
      {name ? (
        <>
          <p className="flex min-h-[4rem] flex-1 items-center justify-center font-bold leading-none tracking-[-0.045em]" style={{ fontSize: codeSize(name) }}>{name}</p>
          <div>
            <p className="truncate text-[15px] font-semibold leading-5">{found && shortCity(found.city)}</p>
            <p className="text-[12px] leading-4">{found && zoneLabel(found.zone, instant)}</p>
          </div>
        </>
      ) : (
        <Tile name="quarter" turn={turn} className="absolute inset-0 h-full w-full" fill="fill-night/10" />
      )}
    </div>
  )
}

const Fact = ({ children, color }) => (
  <div className="flex min-h-[2.75rem] items-center gap-2.5 bg-card px-3 py-1.5">
    <span className={`h-4 w-[3px] shrink-0 ${children ? color : 'bg-line/15'}`} />
    <span className="min-w-0 text-[14px] font-medium leading-[18px]">{children}</span>
  </div>
)

export default function FlightCard({ flight }) {
  const { airline = '', origin = '', destination = '' } = flight ?? {}
  const { instant, date, time } = departureInfo({ origin, scheduled_departure: flight?.scheduled_departure })
  const miles = distanceMiles(origin, destination)
  const from = airport(origin)
  const sun = sunPosition(instant)
  const night = Boolean(from && date) && angleBetween(from.v, toVector([sun.lat, sun.lon])) > Math.PI / 2

  return (
    <section data-feature="flight" className="panel flex flex-col overflow-hidden xl:max-h-[30rem] xl:flex-1">
      <PlaneMosaic night={night} className="aspect-[3/1] shrink-0 md:aspect-[9/4]" />
      <div className="relative grid flex-1 grid-cols-2">
        <End value={origin} color="bg-sky" instant={instant} turn={2} />
        <End value={destination} color="bg-sage" instant={instant} turn={3} />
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
