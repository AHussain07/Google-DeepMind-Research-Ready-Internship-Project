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

// The download endpoint sets Content-Disposition, so a plain link works.
export function materialDownloadUrl(generationId, format) {
  return `${BASE}/generate/${generationId}/download?format=${format}`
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
