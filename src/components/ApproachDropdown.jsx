// Per message response approach. Kept as its own component so the options stay
// in one place and can be reused if we add an approach picker elsewhere.
export const APPROACHES = [
  { value: 'direct', label: 'Direct' },
  { value: 'hint', label: 'Hint based' },
  { value: 'socratic', label: 'Socratic' },
]

export default function ApproachDropdown({ value, onChange, disabled }) {
  return (
    <label className="approach">
      <span className="approach-label">Approach</span>
      <select
        className="approach-select"
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      >
        {APPROACHES.map((approach) => (
          <option key={approach.value} value={approach.value}>
            {approach.label}
          </option>
        ))}
      </select>
    </label>
  )
}
