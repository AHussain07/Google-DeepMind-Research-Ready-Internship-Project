import { useState } from 'react'
import { generateMaterial, materialDownloadUrl } from '../api/studyBot.js'
import Markdown from './Markdown.jsx'

const MATERIAL_TYPES = [
  { id: 'summary', label: 'Summary' },
  { id: 'flashcards', label: 'Flashcards' },
  { id: 'faq', label: 'FAQ' },
  { id: 'study_guide', label: 'Study guide' },
]

const PREVIEW_LIMIT = 900

// Four Generate actions. Clicking one opens a dialog to pick the documents
// to generate from, then shows a preview with Markdown and PDF downloads.
export default function GenerateMenu({ documents }) {
  const [materialType, setMaterialType] = useState(null) // dialog open when set
  const [selectedIds, setSelectedIds] = useState([])
  const [phase, setPhase] = useState('pick') // 'pick' | 'working' | 'done'
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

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

  const preview =
    result && result.content.length > PREVIEW_LIMIT
      ? `${result.content.slice(0, PREVIEW_LIMIT)}…`
      : result?.content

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
                <Markdown className="modal-preview">{preview}</Markdown>
                <div className="modal-actions">
                  <button type="button" className="modal-secondary" onClick={close}>
                    Close
                  </button>
                  {result.materialType === 'flashcards' ? (
                    // Flashcards export to Anki. Fall back to Markdown only when
                    // the Anki deck cannot be built on this server.
                    result.apkgAvailable ? (
                      <a
                        className="modal-primary modal-download"
                        href={materialDownloadUrl(result.generationId, 'apkg')}
                        download
                      >
                        Download Anki deck
                      </a>
                    ) : (
                      <a
                        className="modal-primary modal-download"
                        href={materialDownloadUrl(result.generationId, 'markdown')}
                        download
                      >
                        Download Markdown
                      </a>
                    )
                  ) : (
                    <>
                      <a
                        className="modal-primary modal-download"
                        href={materialDownloadUrl(result.generationId, 'markdown')}
                        download
                      >
                        Download Markdown
                      </a>
                      {result.pdfAvailable && (
                        <a
                          className="modal-primary modal-download"
                          href={materialDownloadUrl(result.generationId, 'pdf')}
                          download
                        >
                          Download PDF
                        </a>
                      )}
                    </>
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
