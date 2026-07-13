import { useState } from 'react'
import ApproachDropdown from './ApproachDropdown.jsx'

export default function MessageInput({ onSend, disabled }) {
  const [question, setQuestion] = useState('')
  const [approach, setApproach] = useState('direct')

  const trimmed = question.trim()
  const canSend = trimmed.length > 0 && !disabled

  function submit(event) {
    event?.preventDefault()
    if (!canSend) return
    onSend({ question: trimmed, approach })
    setQuestion('')
  }

  // A textarea does not submit its form on Enter, so this keeps Enter sending
  // and Shift+Enter inserting a new line.
  function handleKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }

  // A real form, so the send button is a genuine submit control and assistive
  // technology announces the composer as a form rather than a loose textarea.
  return (
    <form className="composer" onSubmit={submit}>
      <div className="composer-row">
        <label className="visually-hidden" htmlFor="question-input">
          Ask a question about your study material
        </label>
        <textarea
          id="question-input"
          className="composer-input"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question about your study material"
          rows={1}
        />
        <button type="submit" className="send-button" disabled={!canSend}>
          Send
        </button>
      </div>

      <div className="composer-controls">
        <ApproachDropdown value={approach} onChange={setApproach} disabled={disabled} />
        <span className="composer-hint">
          Enter to send, Shift and Enter for a new line
        </span>
      </div>
    </form>
  )
}
