import { useState } from 'react'
import { downloadMaterial, generateMaterial } from '../api/studyBot.js'
import Markdown from './Markdown.jsx'

const MATERIAL_TYPES = [
  { id: 'summary', label: 'Summary' },
  { id: 'flashcards', label: 'Flashcards' },
  { id: 'faq', label: 'FAQ' },
  { id: 'study_guide', label: 'Study guide' },
  { id: 'concept_map', label: 'Concept map' },
]

// Long enough to show a whole generation in the usual case. At 900 characters
// a study guide previewed at about one per cent of itself, so the dialog said
// nothing about what had actually been produced.
const PREVIEW_LIMIT = 12000

function buildPreview(content) {
  if (!content || content.length <= PREVIEW_LIMIT) {
    return { text: content, truncated: false }
  }
  let cut = content.slice(0, PREVIEW_LIMIT)
  // Never end inside a fenced block: the unclosed fence would swallow the rest
  // of the preview, and half a diagram cannot be drawn.
  const fences = cut.match(/```/g)?.length ?? 0
  if (fences % 2 === 1) cut = cut.slice(0, cut.lastIndexOf('```'))
  return { text: `${cut.trimEnd()}\n\n…`, truncated: true }
}

// Five Generate actions. Clicking one opens a dialog to pick the documents to
// generate from, then shows a preview alongside every download the server
// managed to build for it: Markdown, PDF, and an Anki deck for flashcards.
export default function GenerateMenu({ documents }) {
  const [materialType, setMaterialType] = useState(null) // dialog open when set
  const [selectedIds, setSelectedIds] = useState([])
  const [phase, setPhase] = useState('pick') // 'pick' | 'working' | 'done'
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [downloading, setDownloading] = useState(null) // the format in flight
  const [downloadError, setDownloadError] = useState(null)

  const readyDocuments = documents.filter((doc) => doc.status === 'ready')
  const activeLabel = MATERIAL_TYPES.find((type) => type.id === materialType)?.label || ''
  const allSelected =
    readyDocuments.length > 0 && selectedIds.length === readyDocuments.length

  function open(typeId) {
    setMaterialType(typeId)
    setSelectedIds([]) // the user picks the documents each time
    setPhase('pick')
    setResult(null)
    setError(null)
    setDownloadError(null)
  }

  function close() {
    if (phase === 'working') return
    setMaterialType(null)
  }

  function toggleDocument(id) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id],
    )
  }

  // One click to generate from everything uploaded, which is the common case
  // once a few weeks of material are indexed.
  function toggleAllDocuments() {
    setSelectedIds(allSelected ? [] : readyDocuments.map((doc) => doc.id))
  }

  async function runGeneration() {
    setPhase('working')
    setError(null)
    try {
      const generated = await generateMaterial({
        materialType,
        documentIds: selectedIds,
      })
      setResult(generated)
      setPhase('done')
    } catch (err) {
      setError(err.message || 'Generation failed. Please try again.')
      setPhase('pick')
    }
  }

  async function download(format) {
    setDownloading(format)
    setDownloadError(null)
    try {
      await downloadMaterial(result.generationId, format, result.filename)
    } catch (err) {
      setDownloadError(err.message || 'That download failed. Please try again.')
    } finally {
      setDownloading(null)
    }
  }

  const preview = buildPreview(result?.content)

  return (
    <div className="generate-bar">
      <span className="generate-label">Generate</span>
      {MATERIAL_TYPES.map((type) => (
        <button
          key={type.id}
          type="button"
          className="generate-button"
          onClick={() => open(type.id)}
        >
          {type.label}
        </button>
      ))}

      {materialType && (
        <div className="modal-backdrop" onClick={close}>
          <div
            className="modal"
            role="dialog"
            aria-label={`Generate ${activeLabel}`}
            onClick={(event) => event.stopPropagation()}
          >
            <h3 className="modal-title">Generate {activeLabel.toLowerCase()}</h3>

            {phase === 'pick' && (
              <>
                <p className="modal-text">
                  Choose the documents to generate from. The result uses only the material
                  in the documents you pick.
                </p>
                {readyDocuments.length === 0 ? (
                  <p className="modal-empty">
                    No documents are ready yet. Upload your material first.
                  </p>
                ) : (
                  <>
                    <div className="modal-doc-head">
                      <span className="modal-doc-count">
                        {selectedIds.length} of {readyDocuments.length} selected
                      </span>
                      <button
                        type="button"
                        className="modal-select-all"
                        onClick={toggleAllDocuments}
                      >
                        {allSelected ? 'Clear all' : 'Select all'}
                      </button>
                    </div>
                    <ul className="modal-doc-list">
                      {readyDocuments.map((doc) => (
                        <li key={doc.id}>
                          <label className="modal-doc-option">
                            <input
                              type="checkbox"
                              checked={selectedIds.includes(doc.id)}
                              onChange={() => toggleDocument(doc.id)}
                            />
                            <span className="modal-doc-name" title={doc.name}>
                              {doc.name}
                            </span>
                          </label>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
                {error && <p className="modal-error">{error}</p>}
                <div className="modal-actions">
                  <button type="button" className="modal-secondary" onClick={close}>
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="modal-primary"
                    disabled={selectedIds.length === 0}
                    onClick={runGeneration}
                  >
                    Generate
                  </button>
                </div>
              </>
            )}

            {phase === 'working' && (
              <div className="modal-working">
                <span className="document-spinner" aria-hidden="true" />
                <p className="modal-text">
                  Generating your {activeLabel.toLowerCase()}. This can take a little
                  while.
                </p>
              </div>
            )}

            {phase === 'done' && result && (
              <>
                <Markdown className="modal-preview">{preview.text}</Markdown>
                {preview.truncated && (
                  <p className="modal-note">
                    Preview shortened. The download has the whole{' '}
                    {activeLabel.toLowerCase()}.
                  </p>
                )}
                {downloadError && <p className="modal-error">{downloadError}</p>}
                <div className="modal-actions">
                  <button type="button" className="modal-secondary" onClick={close}>
                    Close
                  </button>
                  {/* Every format the server built for this material. The Anki
                      deck is offered alongside the others rather than in place
                      of them, so flashcards keep their Markdown and PDF too. */}
                  <button
                    type="button"
                    className="modal-primary modal-download"
                    disabled={downloading !== null}
                    onClick={() => download('markdown')}
                  >
                    {downloading === 'markdown' ? 'Preparing…' : 'Download Markdown'}
                  </button>
                  {result.pdfAvailable && (
                    <button
                      type="button"
                      className="modal-primary modal-download"
                      disabled={downloading !== null}
                      onClick={() => download('pdf')}
                    >
                      {downloading === 'pdf' ? 'Preparing…' : 'Download PDF'}
                    </button>
                  )}
                  {result.apkgAvailable && (
                    <button
                      type="button"
                      className="modal-primary modal-download"
                      disabled={downloading !== null}
                      onClick={() => download('apkg')}
                    >
                      {downloading === 'apkg' ? 'Preparing…' : 'Download Anki deck'}
                    </button>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
