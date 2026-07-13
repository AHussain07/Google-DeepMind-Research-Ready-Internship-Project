import { useState } from 'react'
import ApproachDropdown from './ApproachDropdown.jsx'

export default function MessageInput({ onSend, disabled }) {
  const [question, setQuestion] = useState('')
  const [approach, setApproach] = useState('direct')

  const trimmed = question.trim()
  const canSend = trimmed.length > 0 && !disabled

  function submit() {
    if (!canSend) return
    onSend({ question: trimmed, approach })
    setQuestion('')
  }

  // Enter sends, Shift+Enter adds a new line.
  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }

  return (
    <div className="composer">
      <div className="composer-row">
        <textarea
          className="composer-input"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question about your study material"
          rows={1}
        />
        <button
          type="button"
          className="send-button"
          onClick={submit}
          disabled={!canSend}
          aria-label="Send question"
        >
          Send
        </button>
      </div>

      <div className="composer-controls">
        <ApproachDropdown
          value={approach}
          onChange={setApproach}
          disabled={disabled}
        />
        <span className="composer-hint">
          Enter to send, Shift and Enter for a new line
        </span>
      </div>
    </div>
  )
}
