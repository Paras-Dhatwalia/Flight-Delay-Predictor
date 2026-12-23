const Line = ({ children, className = 'h-[18px] w-[18px]' }) => (
  <svg
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.75"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
    aria-hidden="true"
  >
    {children}
  </svg>
)

// Nose points up; rotate it to match a heading
export const PLANE_PATH =
  'M21 16v-2l-8-5V3.5a1.5 1.5 0 0 0-3 0V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5z'

export const PlaneIcon = ({ className = 'h-[18px] w-[18px]' }) => (
  <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
    <path d={PLANE_PATH} />
  </svg>
)

export const SunIcon = () => (
  <Line>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
  </Line>
)

export const MoonIcon = () => (
  <Line>
    <path d="M20.5 13.5A8.5 8.5 0 1 1 10.5 3.5a6.5 6.5 0 0 0 10 10z" />
  </Line>
)

export const AlertIcon = () => (
  <Line className="mt-px h-[18px] w-[18px] shrink-0">
    <path d="M12 3.5 2.5 20h19zM12 10v4M12 17h.01" />
  </Line>
)

export const SwapIcon = () => (
  <Line className="h-4 w-4">
    <path d="M7 4 3 8l4 4M3 8h14M17 12l4 4-4 4M21 16H7" />
  </Line>
)

export const CloseIcon = () => (
  <Line>
    <path d="M6 6l12 12M18 6 6 18" />
  </Line>
)
