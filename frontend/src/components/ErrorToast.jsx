import { AlertIcon, CloseIcon } from './Icons'

// Stays until it is dismissed or the flight is tried again
export default function ErrorToast({ message, onRetry, onDismiss }) {
  return (
    <div
      role="alert"
      className="fixed left-3 right-3 top-3 z-50 flex items-start gap-3 rounded-2xl bg-coral py-3.5 pl-4 pr-2.5 text-night shadow-[0_12px_32px_rgb(0_0_0/0.3)] motion-safe:animate-rise sm:left-auto sm:max-w-sm"
    >
      <AlertIcon />
      <div className="min-w-0 flex-1">
        <p className="break-words text-sm font-medium leading-5">{message}</p>
        <button
          type="button"
          onClick={onRetry}
          className="mt-2.5 min-h-[2.5rem] rounded-[10px] bg-night px-4 text-sm font-medium text-white transition-transform duration-150 ease-out active:scale-[0.97] focus:outline-none focus-visible:ring-2 focus-visible:ring-white"
        >
          Try again
        </button>
      </div>
      <button
        type="button"
        onClick={onDismiss}
        className="-my-1.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition-colors duration-150 hover:bg-night/10 active:bg-night/20 focus:outline-none focus-visible:ring-2 focus-visible:ring-night"
        aria-label="Dismiss"
      >
        <CloseIcon />
      </button>
    </div>
  )
}
