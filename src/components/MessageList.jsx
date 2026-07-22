import { useEffect, useRef } from 'react'
import ConfidenceBadge from './ConfidenceBadge.jsx'
import Markdown from './Markdown.jsx'
import SourceChips from './SourceChips.jsx'
import TypingIndicator from './TypingIndicator.jsx'

function EmptyState() {
  return (
    <div className="empty-state">
      <p className="empty-state-eyebrow">Reading room</p>
      <h2 className="empty-state-title">
        Ask about your <mark className="hl">study material</mark>
      </h2>
      <p className="empty-state-text">
        Upload your notes on the right, then ask a question to get started. Choose a
        Direct, Hint based or Socratic answer for each question — the tutor works only
        from what you give it.
      </p>
    </div>
  )
}

export default function MessageList({ messages, isResponding, isLoadingMessages }) {
  const endRef = useRef(null)

  // Keep the newest message and the typing indicator in view.
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isResponding])

  // While the conversation history is being fetched, show a loading state
  // rather than the misleading "no messages yet" empty state.
  if (messages.length === 0 && isLoadingMessages) {
    return (
      <div className="message-list">
        <div className="messages-loading">
          <span className="document-spinner" aria-hidden="true" />
          Loading conversation…
        </div>
      </div>
    )
  }

  if (messages.length === 0 && !isResponding) {
    return (
      <div className="message-list">
        <EmptyState />
      </div>
    )
  }

  return (
    // aria-live announces each new answer to a screen reader as it arrives.
    // "polite" waits for the user to finish what they are doing; the tutor's
    // reply is not urgent enough to interrupt them mid-sentence.
    <div className="message-list" role="log" aria-live="polite" aria-atomic="false">
      {messages.map((message) => (
        <div key={message.id} className={`message message-${message.role}`}>
          {/* The student's own text is shown verbatim; only the model replies
              in Markdown, so only those are rendered as Markdown. */}
          {message.role === 'bot' ? (
            <div className="message-bubble">
              <Markdown>{message.text}</Markdown>
            </div>
          ) : (
            <div className="message-bubble">{message.text}</div>
          )}
          {message.role === 'bot' && (
            <ConfidenceBadge
              confidence={message.confidence}
              retrievalStrength={message.retrievalStrength}
            />
          )}
          {message.role === 'bot' && <SourceChips sources={message.sources} />}
        </div>
      ))}

      {isResponding && (
        <div className="message message-bot">
          <div className="message-bubble message-bubble-typing">
            <TypingIndicator />
          </div>
        </div>
      )}

      <div ref={endRef} />
    </div>
  )
}
