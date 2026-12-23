import LoadingSkeleton from './LoadingSkeleton'

// Desktop: the map fills the page, the flight stands in a tall column on the left and the
// answer lies in a row along the bottom edge. `data-map-stage` marks the free part in
// between; the map keeps the route inside it.
// Narrower: the map is the top of the page and everything else follows below it.
export default function Shell({ header, map, form, flight, dial, weather, factors, footer, hasResult, loading }) {
  const showRow = hasResult || loading

  return (
    <div className="relative min-h-dvh overflow-hidden">
      <div className="absolute inset-x-0 top-0 h-[23.5rem] md:h-[29rem] xl:h-full">{map}</div>

      <div className="relative flex flex-col gap-3 p-3 md:p-4 xl:min-h-dvh xl:flex-row xl:p-3">
        <div className="contents xl:flex xl:w-[405px] xl:shrink-0 xl:flex-col xl:gap-2">
          <header className="order-1">{header}</header>
          <div className="order-3 grid gap-3 md:grid-cols-2 md:gap-4 xl:flex xl:flex-1 xl:flex-col xl:gap-2">
            {flight}
            {form}
          </div>
          <footer className="order-5">{footer}</footer>
        </div>

        <div className="contents xl:flex xl:min-w-0 xl:flex-1 xl:flex-col xl:gap-3">
          <div data-map-stage className="order-2 h-[14.5rem] md:h-[20rem] xl:h-auto xl:min-h-[20rem] xl:flex-1" />
          {showRow && (
            <div className="order-4 grid gap-3 md:grid-cols-2 md:gap-4 xl:grid-cols-[minmax(0,15.5rem)_minmax(0,1fr)_minmax(0,1.15fr)] min-[1400px]:!grid-cols-[minmax(0,17.5rem)_minmax(0,1fr)_minmax(0,1.08fr)] xl:gap-3">
              {(loading ? [0, 1, 2] : [dial, weather, factors]).map((slot, i) => (
                <div
                  key={`${i}-${loading}`}
                  className={`min-w-0 ${i === 2 ? 'md:col-span-2 xl:col-span-1' : ''} ${loading ? 'xl:h-[21rem]' : 'motion-safe:animate-rise'}`}
                  style={loading ? undefined : { animationDelay: `${i * 70}ms` }}
                >
                  {loading ? <LoadingSkeleton offset={i * 3} /> : slot}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
