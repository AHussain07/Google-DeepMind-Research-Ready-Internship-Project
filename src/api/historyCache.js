/*
 * Stale-while-revalidate cache for chat history.
 *
 * The backend serves history quickly once it is up, but on a cold start the
 * page sits blank while the backend boots and the first requests round trip.
 * Persisting the last-known history to localStorage lets the sidebar and the
 * open chat paint on the very first render, before any fetch. The network then
 * revalidates in the background and remains the source of truth.
 *
 * Every access is guarded: private-mode, quota, and corrupt JSON must all read
 * as a cache miss rather than break the app.
 */

const KEY = 'studybot.history.v1'

// Cap how much we persist so the key cannot grow without bound. We keep the
// full conversation list (it is small: id + title) but only the messages for
// the most recent conversations, which is what the user is likely to reopen.
const MAX_CACHED_MESSAGE_CONVERSATIONS = 10

export function readCache() {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return null
    const data = JSON.parse(raw)
    if (!data || !Array.isArray(data.conversations)) return null
    return {
      conversations: data.conversations,
      messagesByConv:
        data.messagesByConv && typeof data.messagesByConv === 'object'
          ? data.messagesByConv
          : {},
    }
  } catch {
    return null
  }
}

export function writeCache({ conversations, messagesByConv }) {
  try {
    // Keep messages only for the most recent conversations. The list is already
    // ordered most-recent-first by the backend, so the head of it wins.
    const keepIds = new Set(
      (conversations || []).slice(0, MAX_CACHED_MESSAGE_CONVERSATIONS).map((c) => c.id),
    )
    const trimmedMessages = {}
    for (const [id, messages] of Object.entries(messagesByConv || {})) {
      if (keepIds.has(id)) trimmedMessages[id] = messages
    }
    localStorage.setItem(
      KEY,
      JSON.stringify({
        conversations: conversations || [],
        messagesByConv: trimmedMessages,
      }),
    )
  } catch {
    // Private mode or quota exceeded: skip caching, the app still works.
  }
}
