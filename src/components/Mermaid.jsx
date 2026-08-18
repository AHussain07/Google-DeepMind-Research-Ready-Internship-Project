import { useEffect, useRef, useState } from 'react'

/*
 * Draws one Mermaid diagram.
 *
 * The flashcards prompt asks the model for a Mermaid diagram wherever a visual
 * would help (network topologies, sequences, flow charts), and it produces
 * them, so the fenced block has to become a picture rather than a wall of
 * source. Mermaid is loaded on demand: most generated material has no diagram
 * at all, and the library is far larger than the rest of the app.
 *
 * securityLevel 'strict' is what keeps this safe. The diagram text comes from
 * the model, and under strict Mermaid sanitises the labels and refuses HTML in
 * them, so the SVG written to the DOM below cannot carry markup from the
 * generated material.
 *
 * Models do sometimes emit Mermaid that will not parse, and a truncated
 * preview can cut a diagram in half, so a failure falls back to showing the
 * source instead of losing the card's content.
 */

let mermaidPromise = null

function loadMermaid() {
  if (!mermaidPromise) {
    mermaidPromise = import('mermaid').then(({ default: mermaid }) => {
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        theme: 'base',
        fontFamily: 'inherit',
        themeVariables: {
          background: '#faf9f4',
          primaryColor: '#eef2ec',
          primaryTextColor: '#242a22',
          primaryBorderColor: '#1f4d3d',
          lineColor: '#1f4d3d',
          secondaryColor: '#f3ede0',
          tertiaryColor: '#faf9f4',
        },
      })
      return mermaid
    })
  }
  return mermaidPromise
}

let diagramCount = 0

export default function Mermaid({ chart }) {
  const [svg, setSvg] = useState(null)
  const [failed, setFailed] = useState(false)
  const idRef = useRef(`mermaid-${(diagramCount += 1)}`)

  useEffect(() => {
    const id = idRef.current
    let active = true
    setSvg(null)
    setFailed(false)

    loadMermaid()
      .then((mermaid) => mermaid.render(id, chart))
      .then(({ svg: rendered }) => {
        if (active) setSvg(rendered)
      })
      .catch(() => {
        if (active) setFailed(true)
      })

    return () => {
      active = false
      // A failed render leaves its measuring element behind.
      document.getElementById(`d${id}`)?.remove()
    }
  }, [chart])

  if (failed) {
    return (
      <pre className="mermaid-source">
        <code>{chart}</code>
      </pre>
    )
  }

  if (!svg) return <div className="mermaid-loading">Drawing diagram…</div>

  return <div className="mermaid-diagram" dangerouslySetInnerHTML={{ __html: svg }} />
}
