import { useCallback, useEffect, useState } from 'react'
import ChatHistory from './components/ChatHistory.jsx'
import ConversationPanel from './components/ConversationPanel.jsx'
import DocumentsPanel from './components/DocumentsPanel.jsx'
import Toast from './components/Toast.jsx'
import {
  getConversations,
  getMessages,
  createConversation,
  deleteConversation,
  sendMessageStream,
  getDocuments,
  uploadDocument,
  deleteDocument,
  waitForBackend,
} from './api/studyBot.js'
import { readCache, writeCache } from './api/historyCache.js'

const NEW_CHAT_TITLE = 'New chat'

let localMessageCount = 0
const makeMessageId = () => `msg-${Date.now()}-${localMessageCount++}`

// Seed from the browser cache so the sidebar and the last open chat paint on the
// first render, before the backend has even answered. The network revalidates
// below and stays the source of truth.
const cached = readCache()

export default function App() {
  const [conversations, setConversations] = useState(cached?.conversations ?? [])
  const [activeId, setActiveId] = useState(cached?.conversations?.[0]?.id ?? null)
  const [messagesByConv, setMessagesByConv] = useState(cached?.messagesByConv ?? {})
  const [documents, setDocuments] = useState([])
  const [isResponding, setIsResponding] = useState(false)
  // True once the first token of an answer has arrived, so the typing dots can
  // give way to the answer itself.
  const [isStreaming, setIsStreaming] = useState(false)
  const [isLoadingMessages, setIsLoadingMessages] = useState(false)
  const [error, setError] = useState(null)

  const dismissError = useCallback(() => setError(null), [])

  // Which side drawer is open on narrow screens.
  const [openDrawer, setOpenDrawer] = useState(null) // 'history' | 'documents' | null

  // Initial load of history and documents.
  useEffect(() => {
    let active = true
    const controller = new AbortController()

    async function load() {
      // The backend may still be starting when the page first opens (npm run
      // dev launches both together). Wait on the cheap health endpoint so the
      // UI attaches the instant the backend binds its port, instead of losing
      // seconds to slow failures on the real data endpoints. The cached history
      // (seeded above) keeps the panels populated meanwhile.
      const ready = await waitForBackend({ signal: controller.signal })
      if (!active || !ready) return

      let convs = []
      let docs = []
      try {
        ;[convs, docs] = await Promise.all([getConversations(), getDocuments()])
      } catch {
        return // backend answered health but not yet the data; cache stays shown
      }
      if (!active) return

      setConversations(convs)
      setDocuments(docs)

      if (convs.length > 0) {
        const first = convs[0]
        setActiveId(first.id)
        // Only show the loading state when there is nothing cached to show; if
        // the cache already painted this chat, revalidate silently underneath.
        const haveCached = cached?.messagesByConv?.[first.id] !== undefined
        if (!haveCached) setIsLoadingMessages(true)
        try {
          // A couple of retries in case the backend is still warming up.
          let messages = null
          for (let attempt = 0; attempt < 3 && active; attempt++) {
            try {
              messages = await getMessages(first.id)
              break
            } catch {
              await new Promise((resolve) => setTimeout(resolve, 800))
            }
          }
          if (active && messages) {
            setMessagesByConv((prev) => ({ ...prev, [first.id]: messages }))
          }
        } finally {
          if (active) setIsLoadingMessages(false)
        }
      }
    }

    load()
    return () => {
      active = false
      controller.abort()
    }
  }, [])

  // Persist history to the browser so the next cold start paints instantly. This
  // covers every mutation (send, new chat, delete, selection) since they all
  // flow through these two pieces of state.
  useEffect(() => {
    writeCache({ conversations, messagesByConv })
  }, [conversations, messagesByConv])

  const activeMessages = activeId ? messagesByConv[activeId] || [] : []
  const activeConversation = conversations.find((c) => c.id === activeId)
  const activeTitle = activeConversation?.title || NEW_CHAT_TITLE

  async function handleSelectConversation(id) {
    setActiveId(id)
    setOpenDrawer(null)
    if (messagesByConv[id] === undefined) {
      setIsLoadingMessages(true)
      try {
        const messages = await getMessages(id)
        setMessagesByConv((prev) => ({ ...prev, [id]: messages }))
      } catch (err) {
        setError(err.message || 'That chat could not be loaded.')
      } finally {
        setIsLoadingMessages(false)
      }
    }
  }

  async function handleDeleteConversation(id) {
    const remaining = conversations.filter((c) => c.id !== id)
    setConversations(remaining)
    setMessagesByConv((prev) => {
      const next = { ...prev }
      delete next[id]
      return next
    })

    // If the open chat was deleted, fall back to the next one, or an empty view.
    if (activeId === id) {
      const nextActive = remaining[0]
      setActiveId(nextActive ? nextActive.id : null)
      if (nextActive && messagesByConv[nextActive.id] === undefined) {
        setIsLoadingMessages(true)
        try {
          const messages = await getMessages(nextActive.id)
          setMessagesByConv((prev) => ({ ...prev, [nextActive.id]: messages }))
        } catch (err) {
          setError(err.message || 'That chat could not be loaded.')
        } finally {
          setIsLoadingMessages(false)
        }
      }
    }

    try {
      await deleteConversation(id)
    } catch (error) {
      // Put the chat back: it still exists on the server.
      setConversations(conversations)
      setError(error.message || 'That chat could not be deleted.')
    }
  }

  async function handleNewChat() {
    try {
      const conv = await createConversation()
      setConversations((prev) => [{ id: conv.id, title: conv.title }, ...prev])
      setMessagesByConv((prev) => ({ ...prev, [conv.id]: [] }))
      setActiveId(conv.id)
      setOpenDrawer(null)
    } catch (err) {
      setError(err.message || 'A new chat could not be started.')
    }
  }

  async function handleSend({ question, approach }) {
    // Make sure a backend conversation exists to write into.
    let conversationId = activeId
    if (!conversationId) {
      try {
        const conv = await createConversation()
        conversationId = conv.id
        setConversations((prev) => [{ id: conv.id, title: conv.title }, ...prev])
        setMessagesByConv((prev) => ({ ...prev, [conv.id]: [] }))
        setActiveId(conv.id)
      } catch (err) {
        setError(err.message || 'A new chat could not be started.')
        return
      }
    }

    const userMessage = {
      id: makeMessageId(),
      role: 'user',
      text: question,
      approach,
    }

    setMessagesByConv((prev) => ({
      ...prev,
      [conversationId]: [...(prev[conversationId] || []), userMessage],
    }))

    // Show the question as the title straight away so the sidebar does not sit
    // on "New chat" while the answer is generated. This is provisional: the
    // backend owns the naming rule and its title replaces this one below. The
    // history row truncates with an ellipsis in CSS, so the length is fine.
    setConversations((prev) =>
      prev.map((conv) =>
        conv.id === conversationId && conv.title === NEW_CHAT_TITLE
          ? { ...conv, title: question }
          : conv,
      ),
    )

    setIsResponding(true)

    // The bot's bubble is created empty and filled as tokens arrive, so the
    // student reads the answer forming instead of watching a typing indicator
    // through two sequential Gemini calls.
    const streamingId = makeMessageId()
    let streamStarted = false

    try {
      const documentIds = documents
        .filter((doc) => doc.status === 'ready')
        .map((doc) => doc.id)

      const {
        message,
        conversationId: returnedId,
        title,
      } = await sendMessageStream(
        { question, approach, documentIds, conversationId },
        {
          onToken: (text) => {
            setIsStreaming(true)
            setMessagesByConv((prev) => {
              const existing = prev[conversationId] || []
              if (!streamStarted) {
                streamStarted = true
                return {
                  ...prev,
                  [conversationId]: [
                    ...existing,
                    { id: streamingId, role: 'bot', text, sources: [] },
                  ],
                }
              }
              return {
                ...prev,
                [conversationId]: existing.map((m) =>
                  m.id === streamingId ? { ...m, text } : m,
                ),
              }
            })
          },
        },
      )

      const targetId = returnedId || conversationId

      // Replace the streamed placeholder with the finished message, which
      // carries the sources and the confidence score the stream could not.
      setMessagesByConv((prev) => {
        const existing = prev[targetId] || []
        const replaced = existing.some((m) => m.id === streamingId)
        return {
          ...prev,
          [targetId]: replaced
            ? existing.map((m) =>
                m.id === streamingId ? { ...message, id: streamingId } : m,
              )
            : [...existing, message],
        }
      })

      // Adopt the backend's title, replacing the provisional one set above.
      if (title) {
        setConversations((prev) =>
          prev.map((conv) => (conv.id === targetId ? { ...conv, title } : conv)),
        )
      }
    } catch (error) {
      // Drop a half-streamed bubble rather than leaving a truncated answer.
      setMessagesByConv((prev) => ({
        ...prev,
        [conversationId]: (prev[conversationId] || []).filter(
          (m) => m.id !== streamingId,
        ),
      }))
      const message = {
        id: makeMessageId(),
        role: 'bot',
        text: `Sorry, something went wrong. ${error.message || ''}`.trim(),
        sources: [],
      }
      setMessagesByConv((prev) => ({
        ...prev,
        [conversationId]: [...(prev[conversationId] || []), message],
      }))
    } finally {
      setIsResponding(false)
      setIsStreaming(false)
    }
  }

  function handleUpload(files) {
    files.forEach(async (file) => {
      // Optimistically add the document, then let the api drive its status.
      try {
        await uploadDocument(file, (updated) => {
          setDocuments((prev) => {
            const exists = prev.some((doc) => doc.id === updated.id)
            if (exists) {
              return prev.map((doc) => (doc.id === updated.id ? updated : doc))
            }
            return [...prev, updated]
          })
        })
      } catch (error) {
        setError(`${file.name} could not be uploaded. ${error.message || ''}`.trim())
      }
    })
  }

  async function handleRemoveDocument(id) {
    // Remove it optimistically so the list feels responsive, but keep the
    // previous state: if the delete fails the document is still indexed on the
    // server, and leaving it out of the list would be a lie.
    const previous = documents
    setDocuments((prev) => prev.filter((doc) => doc.id !== id))
    try {
      await deleteDocument(id)
    } catch (error) {
      setDocuments(previous)
      setError(error.message || 'That document could not be removed.')
    }
  }

  return (
    <div className="app">
      <div className="mobile-bar">
        <button
          type="button"
          className="mobile-toggle"
          onClick={() => setOpenDrawer(openDrawer === 'history' ? null : 'history')}
        >
          Chats
        </button>
        <span className="mobile-title">{activeTitle}</span>
        <button
          type="button"
          className="mobile-toggle"
          onClick={() => setOpenDrawer(openDrawer === 'documents' ? null : 'documents')}
        >
          Material
        </button>
      </div>

      <div className="layout">
        <div
          className={`panel panel-left${openDrawer === 'history' ? ' panel-open' : ''}`}
        >
          <ChatHistory
            conversations={conversations}
            activeConversationId={activeId}
            onSelect={handleSelectConversation}
            onNewChat={handleNewChat}
            onDelete={handleDeleteConversation}
          />
        </div>

        <div className="panel panel-centre">
          <ConversationPanel
            title={activeTitle}
            messages={activeMessages}
            isResponding={isResponding}
            isStreaming={isStreaming}
            isLoadingMessages={isLoadingMessages}
            onSend={handleSend}
            documents={documents}
          />
        </div>

        <div
          className={`panel panel-right${openDrawer === 'documents' ? ' panel-open' : ''}`}
        >
          <DocumentsPanel
            documents={documents}
            onUpload={handleUpload}
            onRemove={handleRemoveDocument}
          />
        </div>

        {openDrawer && (
          <button
            type="button"
            className="drawer-backdrop"
            aria-label="Close panel"
            onClick={() => setOpenDrawer(null)}
          />
        )}
      </div>

      <Toast message={error} onDismiss={dismissError} />
    </div>
  )
}
