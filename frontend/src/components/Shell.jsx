import { useEffect } from 'react'
import LoadingSkeleton from './LoadingSkeleton'

// Desktop: the map fills the page, the flight and the form stand in a column on the left and
// the answer lies in a row along the bottom edge. `data-map-stage` marks the free part in
// between; the map keeps the route inside it.
// Narrower: the map is the top of the page and everything else follows below it. There the
// form comes first, until there is an answer to show in its place.
export default function Shell({ header, map, form, flight, dial, weather, factors, footer, hasResult, loading }) {
  const answered = hasResult || loading

  // On small screens the answer takes the place of the form, so go to where it will be
  useEffect(() => {
    if (!loading || window.innerWidth >= 1280) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    window.scrollTo({ top: 0, behavior: still ? 'auto' : 'smooth' })
  }, [loading])

  return (
    <div className="relative min-h-dvh overflow-hidden">
      <div className="absolute inset-x-0 top-0 h-[20.5rem] md:h-[29rem] xl:h-full">{map}</div>

      <div className="relative grid grid-cols-1 gap-3 p-3 md:grid-cols-2 md:gap-4 md:p-4 xl:flex xl:min-h-dvh xl:gap-3 xl:p-3">
        <div className="contents xl:flex xl:w-[405px] xl:shrink-0 xl:flex-col xl:gap-2">
          <header className="order-1 md:col-span-2 xl:order-none">{header}</header>
          <div className={`grid min-w-0 xl:order-none xl:min-h-0 xl:flex-1 ${answered ? 'order-3' : 'order-4'}`}>{flight}</div>
          <main className={`min-w-0 xl:order-none ${answered ? 'order-7 md:col-span-2' : 'order-3'}`}>{form}</main>
          <footer className="order-8 md:col-span-2 xl:order-none">{footer}</footer>
        </div>

        <div className="contents xl:flex xl:min-w-0 xl:flex-1 xl:flex-col xl:gap-3">
          <div data-map-stage className="order-2 h-[14rem] md:col-span-2 md:h-[20rem] xl:order-none xl:h-auto xl:min-h-[15rem] xl:flex-1" />
          {answered && (
            <div
              aria-live="polite"
              className="contents xl:grid xl:grid-cols-[17.5rem_minmax(0,1fr)_minmax(0,1.08fr)] xl:gap-3 roomy:grid-cols-[20rem_minmax(0,1fr)_minmax(0,1.08fr)]"
            >
              {(loading ? [0, 1, 2] : [dial, weather, factors]).map((slot, i) => (
                <div
                  key={`${i}-${loading}`}
                  className={`min-w-0 ${['order-4', 'order-5', 'order-6'][i]} xl:order-none ${loading ? 'xl:h-[24rem]' : 'motion-safe:animate-rise'}`}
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
