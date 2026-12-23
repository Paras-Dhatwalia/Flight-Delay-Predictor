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
      className="fixed left-3 right-3 top-3 z-50 flex items-start gap-3 rounded-2xl bg-coral py-3.5 pl-4 pr-2.5 text-night shadow-[0_12px_32px_rgb(0_0_0/0.3)] motion-safe:animate-rise sm:left-auto sm:max-w-sm"
    >
      <AlertIcon />
      <p className="min-w-0 flex-1 break-words text-sm font-medium leading-5">{message}</p>
      <button
        onClick={onDismiss}
        className="-my-1.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition-colors duration-150 hover:bg-night/10 active:bg-night/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-night"
        aria-label="Dismiss"
      >
        <CloseIcon />
      </button>
    </div>
  )
}
