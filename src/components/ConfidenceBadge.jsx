// Faithfulness based confidence for a bot answer. Green when high, amber
// when medium or low, grey when not applicable (refusals or unscored).
export default function ConfidenceBadge({ confidence, retrievalStrength }) {
  if (confidence === undefined) return null

  const level =
    confidence === null ? 'na' : confidence >= 70 ? 'high' : 'medium'
  const label =
    confidence === null ? 'Confidence: n/a' : `Confidence: ${confidence}%`
  const tooltip =
    retrievalStrength === null || retrievalStrength === undefined
      ? 'Share of the answer supported by your materials'
      : `Share of the answer supported by your materials. Retrieval strength: ${Math.round(
          retrievalStrength * 100,
        )}%`

  return (
    <span className={`confidence-badge confidence-${level}`} title={tooltip}>
      {label}
    </span>
  )
}
