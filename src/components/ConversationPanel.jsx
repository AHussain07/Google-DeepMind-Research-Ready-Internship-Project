import GenerateMenu from './GenerateMenu.jsx'
import MessageList from './MessageList.jsx'
import MessageInput from './MessageInput.jsx'

export default function ConversationPanel({
  title,
  messages,
  isResponding,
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

      <MessageList
        messages={messages}
        isResponding={isResponding}
        isLoadingMessages={isLoadingMessages}
      />

      <MessageInput onSend={onSend} disabled={isResponding} />
    </section>
  )
}
