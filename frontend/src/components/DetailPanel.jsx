import { useEffect, useRef } from 'react'
import { CloseIcon } from './Icons'

// Room for more detail, opened in place. On desktop it covers the map and the two cards
// beside the answer, never the answer itself; on small screens it follows its card.
export default function DetailPanel({ title, onClose, children }) {
  const headingRef = useRef(null)

  useEffect(() => {
    const opener = document.activeElement
    headingRef.current.focus({ preventScroll: true })
    if (window.innerWidth < 1280) headingRef.current.closest('section').scrollIntoView({ block: 'start' })
    return () => opener?.isConnected && opener.focus({ preventScroll: true })
  }, [])

  return (
    <section
      aria-label={title}
      onKeyDown={(e) => e.key === 'Escape' && onClose()}
      className="panel flex scroll-mt-3 flex-col overflow-hidden motion-safe:animate-rise xl:absolute xl:inset-y-0 xl:right-0 xl:z-20 xl:left-[18.25rem] roomy:left-[20.75rem]"
    >
      <div className="flex items-center justify-between gap-3 py-2.5 pl-4 pr-2.5">
        <h3 ref={headingRef} tabIndex={-1} className="text-[22px] font-medium leading-7 tracking-[-0.04em] focus:outline-none">{title}</h3>
        <button type="button" onClick={onClose} aria-label="Close" className="button-quiet flex h-10 w-10 shrink-0 items-center justify-center">
          <CloseIcon />
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-4" tabIndex={-1}>{children}</div>
    </section>
  )
}
