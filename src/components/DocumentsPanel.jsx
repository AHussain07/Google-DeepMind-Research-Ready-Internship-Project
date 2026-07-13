import UploadArea from './UploadArea.jsx'
import DocumentItem from './DocumentItem.jsx'

export default function DocumentsPanel({ documents, onUpload, onRemove }) {
  return (
    <aside className="documents">
      <header className="documents-header">
        <h2 className="documents-title">Study material</h2>
        <p className="documents-subtitle">
          The bot answers using the documents below.
        </p>
      </header>

      <UploadArea onFiles={onUpload} />

      {documents.length === 0 ? (
        <p className="documents-empty">
          No documents yet. Add some material to get better answers.
        </p>
      ) : (
        <ul className="documents-list">
          {documents.map((document) => (
            <DocumentItem
              key={document.id}
              document={document}
              onRemove={onRemove}
            />
          ))}
        </ul>
      )}
    </aside>
  )
}
