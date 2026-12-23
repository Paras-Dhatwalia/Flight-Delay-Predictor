import { Fragment, useEffect, useRef, useSyncExternalStore } from 'react'
import LoadingSkeleton from './LoadingSkeleton'

const wide = window.matchMedia('(min-width: 1280px)')
const watchWidth = (onChange) => {
  wide.addEventListener('change', onChange)
  return () => wide.removeEventListener('change', onChange)
}
const useWide = () => useSyncExternalStore(watchWidth, () => wide.matches)

const Slot = ({ index, loading, stale, children }) => (
  <div
    className={`min-w-0 ${loading ? 'xl:h-[24rem]' : 'transition-[filter] duration-300 motion-safe:animate-rise'} ${stale ? 'saturate-[0.15]' : ''}`}
    style={loading ? undefined : { animationDelay: `${index * 70}ms` }}
  >
    {loading ? <LoadingSkeleton offset={index * 3} /> : children}
  </div>
)

// Desktop: the map fills the page, the flight and the form stand in a column on the left and
// the answer lies in a row along the bottom edge. `data-map-stage` marks the free part in
// between; the map keeps the route inside it. Details open over that part.
// Narrower: the map is the top of the page and everything else follows below it. There the
// form comes first, until there is an answer to show in its place.
export default function Shell({ header, map, form, flight, notice, dial, weather, factors, times, allFactors, footer, hasResult, loading, stale }) {
  const isWide = useWide()
  const answerRef = useRef(null)
  const answered = hasResult || loading

  // On small screens the answer takes the place of the form, so go to where it will be
  useEffect(() => {
    if (!loading || wide.matches) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    answerRef.current?.focus({ preventScroll: true })
    window.scrollTo({ top: 0, behavior: still ? 'auto' : 'smooth' })
  }, [loading])

  const slot = (index, child) => <Slot key={`${index}-${loading}`} index={index} loading={loading} stale={stale}>{child}</Slot>
  const ticket = <div className={`grid min-w-0 xl:min-h-0 xl:flex-1 ${stale ? 'saturate-[0.15]' : ''}`}>{flight}</div>

  if (isWide) {
    return (
      <div className="relative min-h-dvh overflow-hidden">
        <div className="absolute inset-0">{map}</div>
        <div className="relative flex min-h-dvh gap-3 p-3">
          <div className="flex w-[405px] shrink-0 flex-col gap-2">
            <header>{header}</header>
            {ticket}
            <main>{form}</main>
            <footer>{footer}</footer>
          </div>
          <div className="relative flex min-w-0 flex-1 flex-col gap-3">
            <div data-map-stage className={`flex-1 ${notice ? 'min-h-[10rem]' : 'min-h-[13rem]'}`} />
            {notice}
            {answered && (
              <div className="grid grid-cols-[17.5rem_minmax(0,1fr)_minmax(0,1.08fr)] gap-3 roomy:grid-cols-[20rem_minmax(0,1fr)_minmax(0,1.08fr)]">
                {slot(0, dial)}
                {slot(1, weather)}
                {slot(2, factors)}
              </div>
            )}
            {times}
            {allFactors}
          </div>
        </div>
      </div>
    )
  }

  // In the order they are read, so that Tab and screen readers follow the page
  const formAndMore = <main key="form" className={answered ? 'min-w-0 md:col-span-2' : 'min-w-0'}>{form}</main>
  return (
    <div className="relative min-h-dvh overflow-hidden">
      <div className={`absolute inset-x-0 top-0 md:h-[29rem] ${answered ? 'h-[17.5rem]' : 'h-[20.5rem]'}`}>{map}</div>
      <div className="relative grid grid-cols-1 gap-3 p-3 md:grid-cols-2 md:gap-4 md:p-4">
        <header key="header" className="md:col-span-2">{header}</header>
        <div key="stage" data-map-stage className={`md:col-span-2 md:h-[20rem] ${answered ? 'h-[11rem]' : 'h-[14rem]'}`} />
        {!answered && formAndMore}
        {notice && <div key="notice" className="md:col-span-2">{notice}</div>}
        <div key="flight" ref={answerRef} tabIndex={-1} className="grid min-w-0 focus:outline-none">{ticket}</div>
        {answered && (
          <Fragment key="answer">
            {slot(0, dial)}
            {times && <div className="min-w-0 md:col-span-2">{times}</div>}
            {slot(1, weather)}
            {slot(2, factors)}
            {allFactors && <div className="min-w-0 md:col-span-2">{allFactors}</div>}
          </Fragment>
        )}
        {answered && formAndMore}
        <footer key="footer" className="md:col-span-2">{footer}</footer>
      </div>
    </div>
  )
}
