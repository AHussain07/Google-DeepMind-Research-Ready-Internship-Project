const TYPE_ICONS = {
  pdf: '📕',
  doc: '📘',
  docx: '📘',
  txt: '📄',
  md: '📝',
  pptx: '📙',
  csv: '📊',
  file: '📄',
}

const STATUS_LABELS = {
  uploading: 'Uploading',
  indexing: 'Indexing',
  ready: 'Ready',
  error: 'Error',
}

export default function DocumentItem({ document, onRemove }) {
  const icon = TYPE_ICONS[document.type] || TYPE_ICONS.file
  const isBusy = document.status === 'uploading' || document.status === 'indexing'

  return (
    <li className="document-item">
      <span className="document-icon" aria-hidden="true">
        {icon}
      </span>

      <div className="document-body">
        <span className="document-name" title={document.name}>
          {document.name}
        </span>
        <span
          className={`document-status document-status-${document.status}`}
          title={document.status === 'error' ? document.error || undefined : undefined}
        >
          {isBusy && <span className="document-spinner" aria-hidden="true" />}
          {STATUS_LABELS[document.status] || document.status}
        </span>
      </div>

      <button
        type="button"
        className="document-remove"
        onClick={() => onRemove(document.id)}
        aria-label={`Remove ${document.name}`}
      >
        ×
      </button>
    </li>
  )
}
