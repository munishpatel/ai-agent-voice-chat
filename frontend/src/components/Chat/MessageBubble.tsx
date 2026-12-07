import type { ChatMessage } from '../../hooks/useChat'
import { CitationChips } from './CitationChips'
import { Markdown } from './Markdown'
import { TypingIndicator } from './TypingIndicator'

export function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <p className="max-w-[75%] rounded-3xl bg-hover px-5 py-3 text-lg whitespace-pre-wrap">
          {message.text}
        </p>
      </div>
    )
  }

  const waiting = message.status === 'streaming' && message.text === ''

  return (
    <div className="flex max-w-[85%] flex-col gap-3 text-lg">
      {waiting ? <TypingIndicator /> : <Markdown text={message.text} />}
      {message.status === 'stopped' && <p className="text-sm text-muted">Stopped.</p>}
      {message.status === 'error' && (
        <p role="alert" className="text-sm text-red-600">
          {message.error}
        </p>
      )}
      <CitationChips citations={message.citations} />
    </div>
  )
}
