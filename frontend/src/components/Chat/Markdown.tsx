import { useMemo } from 'react'
import { parseMarkdown, type Inline } from '../../lib/markdown'

function InlineText({ parts }: { parts: Inline[] }) {
  return parts.map((part, index) => {
    if (part.type === 'bold') return <strong key={index}>{part.text}</strong>
    if (part.type === 'link')
      return (
        <a
          key={index}
          href={part.href}
          target="_blank"
          rel="noreferrer"
          className="underline underline-offset-2 hover:text-muted"
        >
          {part.text}
        </a>
      )
    return part.text
  })
}

export function Markdown({ text }: { text: string }) {
  const blocks = useMemo(() => parseMarkdown(text), [text])

  return (
    <div className="flex flex-col gap-3">
      {blocks.map((block, index) => {
        if (block.type === 'paragraph')
          return (
            <p key={index}>
              {block.lines.map((line, i) => (
                <span key={i}>
                  {i > 0 && <br />}
                  <InlineText parts={line} />
                </span>
              ))}
            </p>
          )
        const List = block.ordered ? 'ol' : 'ul'
        return (
          <List
            key={index}
            className={`flex flex-col gap-1 pl-6 ${block.ordered ? 'list-decimal' : 'list-disc'}`}
          >
            {block.items.map((item, i) => (
              <li key={i}>
                <InlineText parts={item} />
              </li>
            ))}
          </List>
        )
      })}
    </div>
  )
}
