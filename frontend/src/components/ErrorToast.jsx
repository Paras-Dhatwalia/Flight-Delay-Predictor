import { useEffect } from 'react'
import { AlertIcon, CloseIcon } from './Icons'

export default function ErrorToast({ message, onDismiss }) {
  useEffect(() => {
    const timer = setTimeout(onDismiss, 5000)
    return () => clearTimeout(timer)
  }, [onDismiss])

  return (
    <div
      role="alert"
      className="fixed left-4 right-4 top-4 z-50 flex items-start gap-3 rounded-xl bg-red-700 py-3 pl-4 pr-2 text-white shadow-[0_8px_24px_rgba(0,0,0,0.16)] motion-safe:animate-rise sm:left-auto sm:max-w-sm"
    >
      <AlertIcon />
      <p className="min-w-0 flex-1 break-words text-sm leading-5">{message}</p>
      <button
        onClick={onDismiss}
        className="-my-1.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition-colors duration-150 hover:bg-white/15 active:bg-white/25 focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
        aria-label="Dismiss"
      >
        <CloseIcon />
      </button>
    </div>
  )
}
