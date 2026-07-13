import GenerateMenu from './GenerateMenu.jsx'
import MessageList from './MessageList.jsx'
import MessageInput from './MessageInput.jsx'

export default function ConversationPanel({
  title,
  messages,
  isResponding,
  isStreaming,
  isLoadingMessages,
  onSend,
  documents,
}) {
  return (
    <section className="conversation">
      <header className="conversation-header">
        <h1 className="conversation-title">{title}</h1>
        <GenerateMenu documents={documents} />
      </header>

      {/* Once tokens start arriving the answer itself is the progress
          indicator, so the typing dots stand down. The input stays disabled
          until the whole exchange is finished and scored. */}
      <MessageList
        messages={messages}
        isResponding={isResponding && !isStreaming}
        isLoadingMessages={isLoadingMessages}
      />

      <MessageInput onSend={onSend} disabled={isResponding} />
    </section>
  )
}
