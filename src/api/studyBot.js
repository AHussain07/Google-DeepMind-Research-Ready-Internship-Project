/*
 * Study Bot API layer.
 *
 * These functions call the FastAPI backend. Requests go to /api and Vite
 * proxies them to the backend (see vite.config.js), so the browser talks to a
 * single origin and there is no CORS to configure.
 *
 * Endpoint mapping:
 *   getConversations()   -> GET    /api/conversations
 *   getMessages(id)      -> GET    /api/conversations/{id}
 *   createConversation() -> POST   /api/conversations
 *   sendMessage(...)     -> POST   /api/chat
 *   getDocuments()       -> GET    /api/documents
 *   uploadDocument(...)  -> POST   /api/documents  (then poll GET /api/documents/{id})
 *   deleteDocument(id)   -> DELETE /api/documents/{id}
 *
 * The mapping helpers below translate the backend shapes into what the UI
 * components expect (for example filename -> name, and source objects -> short
 * label strings for the chips).
 */

const BASE = '/api'

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function http(path, options) {
  const res = await fetch(BASE + path, options)
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail || detail
    } catch {
      // Non JSON error body, keep the status text.
    }
    throw new Error(detail)
  }
  if (res.status === 204) return null
  return res.json()
}

// ---------------------------------------------------------------------------
// Shape mapping (backend -> UI)
// ---------------------------------------------------------------------------

// A source chip is a short label like "S1 · Notes.pdf (pages 3, 7)". The
// backend sends one source per unique document; the S-number matches the
// [Sn] citation markers in the answer text.
function formatSource(source) {
  const label = `${source.filename} (${source.location})`
  return source.number ? `S${source.number} · ${label}` : label
}

function mapDocument(doc) {
  return {
    id: doc.id,
    name: doc.filename,
    type: doc.type,
    status: doc.status,
    error: doc.error || null,
  }
}

function mapMessage(message) {
  return {
    id: message.id,
    role: message.role,
    text: message.text,
    approach: message.approach || undefined,
    sources: (message.sources || []).map(formatSource),
    confidence: message.confidence ?? null,
    retrievalStrength: message.retrieval_strength ?? null,
  }
}

// ---------------------------------------------------------------------------
// Readiness
// ---------------------------------------------------------------------------

// Poll the lightweight health endpoint until the backend answers. During a cold
// start the backend takes a few seconds to bind its port; probing a cheap
// endpoint with a short per-attempt timeout lets the UI attach the instant it is
// up, rather than losing seconds to slow failures on the real data endpoints.
export async function waitForBackend({
  signal,
  perAttemptMs = 1000,
  intervalMs = 300,
} = {}) {
  for (;;) {
    if (signal?.aborted) return false
    const attempt = new AbortController()
    const timer = setTimeout(() => attempt.abort(), perAttemptMs)
    const onAbort = () => attempt.abort()
    signal?.addEventListener('abort', onAbort, { once: true })
    try {
      const res = await fetch(`${BASE}/health`, { signal: attempt.signal })
      if (res.ok) return true
    } catch {
      // Backend not up yet (refused/timed out); fall through and retry.
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    }
    if (signal?.aborted) return false
    await delay(intervalMs)
  }
}

// ---------------------------------------------------------------------------
// Conversations
// ---------------------------------------------------------------------------

export async function getConversations() {
  const conversations = await http('/conversations')
  return conversations.map((c) => ({ id: c.id, title: c.title }))
}

export async function getMessages(conversationId) {
  const conversation = await http(`/conversations/${conversationId}`)
  return conversation.messages.map(mapMessage)
}

export async function createConversation() {
  const conversation = await http('/conversations', { method: 'POST' })
  return { id: conversation.id, title: conversation.title }
}

export async function deleteConversation(conversationId) {
  await http(`/conversations/${conversationId}`, { method: 'DELETE' })
  return { id: conversationId }
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

export async function sendMessage({ question, approach, documentIds, conversationId }) {
  const data = await http('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      approach,
      conversation_id: conversationId ?? null,
      document_ids: documentIds && documentIds.length ? documentIds : null,
    }),
  })

  return {
    conversationId: data.conversation_id,
    // The backend names an untitled conversation after its first question, so
    // its title is authoritative and the UI adopts it rather than guessing.
    title: data.title,
    message: {
      id: `bot-${Date.now()}`,
      role: 'bot',
      text: data.answer,
      sources: (data.sources || []).map(formatSource),
      confidence: data.confidence ?? null,
      retrievalStrength: data.retrieval_strength ?? null,
    },
  }
}

/*
 * The same request as sendMessage, but streamed.
 *
 * The backend answers with Server-Sent Events: `token` events as the model
 * produces text, then one `done` event carrying the sources, confidence and
 * title. onToken is called with each piece so the UI can show the reply
 * forming; the resolved value is the finished message.
 *
 * EventSource cannot be used because it only issues GET requests and this needs
 * a JSON body, so the stream is read off fetch's response body directly.
 */
export async function sendMessageStream(
  { question, approach, documentIds, conversationId },
  { onToken, onStart } = {},
) {
  const response = await fetch(`${BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      approach,
      conversation_id: conversationId ?? null,
      document_ids: documentIds && documentIds.length ? documentIds : null,
    }),
  })

  if (!response.ok || !response.body) {
    let detail = response.statusText
    try {
      detail = (await response.json()).detail || detail
    } catch {
      // Non JSON error body, keep the status text.
    }
    throw new Error(detail)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let text = ''
  let final = null

  // An SSE event ends at a blank line. A chunk off the wire can split an event
  // anywhere, so incomplete tails stay in the buffer until the rest arrives.
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break

    buffer += decoder.decode(value, { stream: true })
    const events = buffer.split('\n\n')
    buffer = events.pop() ?? ''

    for (const event of events) {
      const line = event.split('\n').find((l) => l.startsWith('data: '))
      if (!line) continue

      const payload = JSON.parse(line.slice(6))
      if (payload.type === 'token') {
        text += payload.text
        onToken?.(text)
      } else if (payload.type === 'start') {
        onStart?.(payload.conversation_id)
      } else if (payload.type === 'done') {
        final = payload
      } else if (payload.type === 'error') {
        throw new Error(payload.detail)
      }
    }
  }

  if (!final) throw new Error('The answer was cut short. Please try again.')

  return {
    conversationId: final.conversation_id,
    title: final.title,
    message: {
      id: `bot-${Date.now()}`,
      role: 'bot',
      // The accumulated text and the final answer agree, but the backend's copy
      // is the one that was stored and scored, so it wins.
      text: final.answer || text,
      sources: (final.sources || []).map(formatSource),
      confidence: final.confidence ?? null,
      retrievalStrength: final.retrieval_strength ?? null,
    },
  }
}

// ---------------------------------------------------------------------------
// Generate (study materials)
// ---------------------------------------------------------------------------

export async function generateMaterial({ materialType, documentIds }) {
  const data = await http('/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      material_type: materialType,
      document_ids: documentIds,
    }),
  })

  return {
    generationId: data.generation_id,
    materialType: data.material_type,
    content: data.content,
    filename: data.filename,
    pdfAvailable: data.pdf_available,
    apkgAvailable: data.apkg_available,
  }
}

export function materialDownloadUrl(generationId, format) {
  return `${BASE}/generate/${generationId}/download?format=${format}`
}

const DOWNLOAD_EXTENSIONS = { markdown: 'md', pdf: 'pdf', apkg: 'apkg' }

/*
 * Fetch a generated material and save it.
 *
 * A plain <a download> looked simpler, but the browser follows it whatever the
 * status is: an export the server could not build (or a generation dropped
 * from the in-memory cache by a restart) silently saved the JSON error body as
 * a file, with nothing shown in the dialog. Fetching first means a failure
 * raises and the caller can say so.
 */
export async function downloadMaterial(generationId, format, filename) {
  const res = await fetch(materialDownloadUrl(generationId, format))
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail || detail
    } catch {
      // Non JSON error body, keep the status text.
    }
    throw new Error(detail)
  }

  const blob = await res.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `${filename}.${DOWNLOAD_EXTENSIONS[format] || format}`
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

// ---------------------------------------------------------------------------
// Documents
// ---------------------------------------------------------------------------

export async function getDocuments() {
  const documents = await http('/documents')
  return documents.map(mapDocument)
}

// Uploads the file, then polls the document until it is ready or errors,
// calling onStatusChange for each status so the UI reflects progress. The
// first upload can sit on "indexing" for a while because the backend downloads
// the embedding model the first time it runs.
export async function uploadDocument(file, onStatusChange) {
  const form = new FormData()
  form.append('file', file)

  let doc = mapDocument(await http('/documents', { method: 'POST', body: form }))
  onStatusChange?.(doc)

  const maxAttempts = 300 // about 10 minutes at 2s each, enough for the first model download
  for (let i = 0; i < maxAttempts; i++) {
    if (doc.status === 'ready' || doc.status === 'error') break
    await delay(2000)
    try {
      doc = mapDocument(await http(`/documents/${doc.id}`))
    } catch {
      break // the document was removed while polling
    }
    onStatusChange?.(doc)
  }

  return doc
}

export async function deleteDocument(documentId) {
  await http(`/documents/${documentId}`, { method: 'DELETE' })
  return { id: documentId }
}
