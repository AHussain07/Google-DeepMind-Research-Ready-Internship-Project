import { useRef, useState } from 'react'

export default function UploadArea({ onFiles }) {
  const inputRef = useRef(null)
  const [isDragging, setIsDragging] = useState(false)

  function handleDrop(event) {
    event.preventDefault()
    setIsDragging(false)
    const files = Array.from(event.dataTransfer.files)
    if (files.length) onFiles(files)
  }

  function handleSelect(event) {
    const files = Array.from(event.target.files)
    if (files.length) onFiles(files)
    // Reset so selecting the same file again still fires a change event.
    event.target.value = ''
  }

  return (
    <div
      className={`upload-area${isDragging ? ' upload-area-dragging' : ''}`}
      onDragOver={(event) => {
        event.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
    >
      <p className="upload-title">Drag and drop files here</p>
      <p className="upload-subtitle">or</p>
      <button
        type="button"
        className="browse-button"
        onClick={() => inputRef.current?.click()}
      >
        Browse files
      </button>
      <input
        ref={inputRef}
        type="file"
        multiple
        className="upload-input"
        onChange={handleSelect}
      />
    </div>
  )
}
