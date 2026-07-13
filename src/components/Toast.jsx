import { useEffect } from 'react'

/*
 * A dismissible error message. Replaces window.alert, which blocked the whole
 * page and could not be styled or read by a screen reader in context.
 *
 * role="alert" makes assistive technology announce the message as soon as it
 * appears, without moving focus away from whatever the student was doing.
 */
export default function Toast({ message, onDismiss, duration = 6000 }) {
  useEffect(() => {
    if (!message) return undefined
    const timer = setTimeout(onDismiss, duration)
    return () => clearTimeout(timer)
  }, [message, onDismiss, duration])

  if (!message) return null

  return (
    <div className="toast" role="alert">
      <span className="toast-message">{message}</span>
      <button
        type="button"
        className="toast-dismiss"
        onClick={onDismiss}
        aria-label="Dismiss this message"
      >
        ×
      </button>
    </div>
  )
}
