import { useState } from 'react'
import { issuedAt } from '../utils/flightInfo'

const Point = ({ title, children }) => (
  <div>
    <dt className="font-medium text-ink">{title}</dt>
    <dd>{children}</dd>
  </div>
)

// Closed by default. On desktop it opens upward, over the form.
export default function HowItWorks({ result, flight }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="relative" onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls="how-it-works"
        onClick={() => setOpen(!open)}
        className="panel flex min-h-[2.75rem] w-full items-center justify-between gap-3 px-4 text-left text-[13px] font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        How this works
        <span aria-hidden="true" className="text-[18px] font-normal leading-none">{open ? '−' : '+'}</span>
      </button>
      <div
        id="how-it-works"
        hidden={!open}
        className="panel mt-2 p-4 xl:absolute xl:inset-x-0 xl:bottom-full xl:z-30 xl:mb-2 xl:mt-0 xl:max-h-[calc(100dvh-6rem)] xl:overflow-y-auto"
      >
        <dl className="space-y-2.5 text-[13px] leading-[18px] text-ink-2">
          <Point title="What the number means">
            The chance that the flight lands at least 15 minutes late. In the project&apos;s own words: Binary classification · ≥15 min arrival delay · No post-departure data used.
          </Point>
          <Point title="What it learned from">US flights in 2024. Other years may differ.</Point>
          <Point title="Two models">
            Up to about 3 days ahead, one uses NOAA&apos;s weather forecast. Beyond that, the other uses flight history only.
          </Point>
          <Point title="T-24h Rule">
            The models were trained only on what is known 24 hours before departure. For flights leaving sooner, this page uses NOAA&apos;s newest forecast.
          </Point>
          <Point title="How good it is">
            Better than guessing, far from certain. Given one late and one on-time flight from late 2024, it rated the late one as riskier 67% of the time with a forecast and 62% without. A coin toss gets 50%.
          </Point>
          {result && (
            <Point title="This answer">
              {result.forecast ? `Used the forecast NOAA issued ${issuedAt(result.forecast.issued, flight.origin)}.` : 'Used flight history only.'}
            </Point>
          )}
        </dl>
      </div>
    </div>
  )
}
