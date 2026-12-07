import { ChatInput } from '../components/ChatInput/ChatInput'
import { MessageList } from '../components/Chat/MessageList'
import { useChat } from '../hooks/useChat'

export function OverviewPage() {
  const { messages, isStreaming, send, abort } = useChat()
  const input = <ChatInput onSubmit={send} isStreaming={isStreaming} onStop={abort} />

  if (messages.length === 0) {
    return <div className="flex h-full items-center justify-center px-16 py-8">{input}</div>
  }
  return <MessageList messages={messages} footer={input} />
}
