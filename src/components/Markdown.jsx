import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

/*
 * Renders the model's Markdown.
 *
 * Gemini replies with Markdown (the material prompts ask for it explicitly),
 * so rendering the raw string showed students literal ** markers and dashes.
 *
 * react-markdown does not use dangerouslySetInnerHTML and does not enable raw
 * HTML, so model output cannot inject markup. GFM is on for tables, which the
 * study-guide and FAQ prompts produce.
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
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  )
}
