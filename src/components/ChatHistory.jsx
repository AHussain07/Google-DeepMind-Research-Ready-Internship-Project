export default function ChatHistory({
  conversations,
  activeConversationId,
  onSelect,
  onNewChat,
  onDelete,
}) {
  return (
    <div className="history">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true">
          ¶
        </span>
        <span className="brand-name">Study Bot</span>
      </div>

      <button type="button" className="new-chat-button" onClick={onNewChat}>
        <span className="new-chat-plus" aria-hidden="true">
          +
        </span>
        New chat
      </button>

      <nav className="history-list" aria-label="Chat history">
        {conversations.map((conversation) => {
          const isActive = conversation.id === activeConversationId
          return (
            <div
              key={conversation.id}
              className={`history-row${isActive ? ' history-row-active' : ''}`}
            >
              <button
                type="button"
                className="history-item"
                onClick={() => onSelect(conversation.id)}
              >
                {conversation.title}
              </button>
              <button
                type="button"
                className="history-delete"
                onClick={() => onDelete(conversation.id)}
                aria-label={`Delete ${conversation.title}`}
                title="Delete chat"
              >
                ×
              </button>
            </div>
          )
        })}
      </nav>
    </div>
  )
}
