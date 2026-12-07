/** A tiny Markdown subset: paragraphs, bullet and numbered lists, **bold** and [links](url). */

export type Inline =
  | { type: 'text'; text: string }
  | { type: 'bold'; text: string }
  | { type: 'link'; text: string; href: string }

export type Block =
  | { type: 'paragraph'; lines: Inline[][] }
  | { type: 'list'; ordered: boolean; items: Inline[][] }

const BULLET = /^\s*[-*]\s+(.*)$/
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/
const INLINE = /\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g

export function parseInline(text: string): Inline[] {
  const parts: Inline[] = []
  let last = 0
  for (const match of text.matchAll(INLINE)) {
    if (match.index > last) parts.push({ type: 'text', text: text.slice(last, match.index) })
    const [, bold, linkText, href] = match
    if (bold !== undefined) parts.push({ type: 'bold', text: bold })
    else if (linkText !== undefined && href !== undefined)
      parts.push({ type: 'link', text: linkText, href })
    last = match.index + match[0].length
  }
  if (last < text.length) parts.push({ type: 'text', text: text.slice(last) })
  return parts
}

export function parseMarkdown(source: string): Block[] {
  const blocks: Block[] = []
  for (const line of source.split('\n')) {
    const bullet = BULLET.exec(line)
    const numbered = bullet ? null : NUMBERED.exec(line)
    const previous = blocks.at(-1)

    if (bullet || numbered) {
      const content = (bullet ?? numbered)?.[1] ?? ''
      // A list marker whose text hasn't streamed in yet: don't draw an empty bullet.
      if (content.trim() === '') continue
      const ordered = numbered !== null
      const item = parseInline(content)
      if (previous?.type === 'list' && previous.ordered === ordered) previous.items.push(item)
      else blocks.push({ type: 'list', ordered, items: [item] })
    } else if (line.trim() === '') {
      blocks.push({ type: 'paragraph', lines: [] })
    } else if (previous?.type === 'paragraph') {
      previous.lines.push(parseInline(line))
    } else {
      blocks.push({ type: 'paragraph', lines: [parseInline(line)] })
    }
  }
  return blocks.filter((block) => block.type === 'list' || block.lines.length > 0)
}
