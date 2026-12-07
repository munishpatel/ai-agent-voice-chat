import type { Citation } from '../../hooks/useChat'

export function CitationChips({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null

  return (
    <ul aria-label="Sources" className="flex flex-wrap gap-2">
      {citations.map(({ doc_id, section, score }) => {
        const label = [doc_id, section].filter(Boolean).join(' > ') || 'Source'
        return (
          <li
            key={label}
            title={`Relevance ${score.toFixed(2)}`}
            className="rounded-full border border-ink/20 px-3 py-1 text-sm text-muted"
          >
            {label}
          </li>
        )
      })}
    </ul>
  )
}
