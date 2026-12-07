import { ChatInput } from '../components/ChatInput/ChatInput'
import { MessageList } from '../components/Chat/MessageList'
import { NewConversationButton } from '../components/Chat/NewConversationButton'
import { useChat } from '../hooks/useChat'

export function OverviewPage() {
  const { messages, isStreaming, send, abort, startNew } = useChat()
  const input = <ChatInput onSubmit={send} isStreaming={isStreaming} onStop={abort} />

  if (messages.length === 0) {
    return <div className="flex h-full items-center justify-center px-16 py-8">{input}</div>
  }
  return (
    <div className="relative h-full">
      <div className="absolute top-4 right-6 z-10 bg-white">
        <NewConversationButton onClick={startNew} />
      </div>
      <MessageList messages={messages} footer={input} />
    </div>
  )
}
