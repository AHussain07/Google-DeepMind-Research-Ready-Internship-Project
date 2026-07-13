export default function SourceChips({ sources = [] }) {
  if (!sources.length) return null

  return (
    <div className="source-chips">
      <span className="source-chips-label">Sources</span>
      {sources.map((name) => (
        <span key={name} className="source-chip" title={name}>
          {name}
        </span>
      ))}
    </div>
  )
}
