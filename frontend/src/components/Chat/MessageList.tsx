import type { ReactNode } from 'react'
import type { ChatMessage } from '../../hooks/useChat'
import { useAutoScroll } from '../../hooks/useAutoScroll'
import { MessageBubble } from './MessageBubble'

interface MessageListProps {
  messages: ChatMessage[]
  footer: ReactNode
}

/** Scrolls the conversation, with the composer (`footer`) kept at the bottom. */
export function MessageList({ messages, footer }: MessageListProps) {
  const scrollRef = useAutoScroll<HTMLDivElement>(messages)

  return (
    <div ref={scrollRef} className="h-full overflow-y-auto">
      <div className="mx-auto flex min-h-full max-w-285 flex-col px-16">
        <ol aria-label="Conversation" className="flex flex-1 flex-col gap-8 py-10">
          {messages.map((message) => (
            <li key={message.id}>
              <MessageBubble message={message} />
            </li>
          ))}
        </ol>
        <div className="sticky bottom-0 bg-white pb-8">{footer}</div>
      </div>
    </div>
  )
}
