import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import Mermaid from './Mermaid.jsx'

/*
 * Renders the model's Markdown.
 *
 * Gemini replies with Markdown (the material prompts ask for it explicitly),
 * so rendering the raw string showed students literal ** markers and dashes.
 *
 * react-markdown does not use dangerouslySetInnerHTML and does not enable raw
 * HTML, so model output cannot inject markup. GFM is on for tables, which the
 * study-guide and FAQ prompts produce. A ```mermaid block is drawn as a
 * diagram; see Mermaid.jsx for how that stays safe.
 */
export default function Markdown({ children, className = '' }) {
  return (
    <div className={`markdown ${className}`.trim()}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // Any link in generated material points outside the app.
          a: ({ node: _node, ...props }) => (
            <a {...props} target="_blank" rel="noopener noreferrer" />
          ),
          // A diagram is a block element, so it replaces the <pre> wrapper
          // rather than sitting inside it.
          pre: ({ node, children, ...props }) => {
            const classes = node?.children?.[0]?.properties?.className
            const isMermaid = []
              .concat(classes || [])
              .some((name) => name === 'language-mermaid')
            return isMermaid ? children : <pre {...props}>{children}</pre>
          },
          code: ({ node: _node, className: codeClass, children: code, ...props }) => {
            if (/\blanguage-mermaid\b/.test(codeClass || '')) {
              return <Mermaid chart={String(code).trim()} />
            }
            return (
              <code className={codeClass} {...props}>
                {code}
              </code>
            )
          },
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  )
}
