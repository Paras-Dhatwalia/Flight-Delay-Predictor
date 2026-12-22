const Block = ({ className }) => <div className={`rounded bg-raised ${className}`} />

export default function LoadingSkeleton() {
  return (
    <div
      className="mt-6 grid overflow-hidden rounded-2xl border border-ink/10 bg-card motion-safe:animate-pulse lg:mt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]"
      aria-hidden="true"
    >
      {/* Dial placeholder */}
      <div className="border-b border-ink/10 p-5 sm:p-8 lg:border-r">
        <div className="mx-auto aspect-[2/1] w-full max-w-[20rem] rounded-t-full bg-raised" />
        <Block className="mt-8 h-4 w-20" />
        <Block className="mt-3 h-8 w-36" />
        <Block className="mt-3 h-4 w-full max-w-xs" />
      </div>

      {/* Weather and factor placeholders */}
      <div className="space-y-4 p-5 sm:p-8">
        <Block className="h-5 w-24" />
        {Array.from({ length: 7 }, (_, i) => (
          <Block key={i} className="h-5" />
        ))}
      </div>
    </div>
  )
}
