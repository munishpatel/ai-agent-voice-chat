import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../lib/api'
import { getConversationId } from '../lib/conversation'
import { postSse, type ChatEventMap } from '../lib/sse'

export type Citation = ChatEventMap['citation']

export interface UserMessage {
  id: string
  role: 'user'
  text: string
}

export interface AssistantMessage {
  id: string
  role: 'assistant'
  text: string
  citations: Citation[]
  status: 'streaming' | 'done' | 'stopped' | 'error'
  error?: string
}

export type ChatMessage = UserMessage | AssistantMessage

export interface Chat {
  messages: ChatMessage[]
  isStreaming: boolean
  send: (text: string) => void
  abort: () => void
}

/** Same section cited by several chunks: keep one chip, with the best score. */
function addCitation(citations: Citation[], citation: Citation): Citation[] {
  const same = (c: Citation) => c.doc_id === citation.doc_id && c.section === citation.section
  const existing = citations.find(same)
  if (!existing) return [...citations, citation]
  if (existing.score >= citation.score) return citations
  return citations.map((c) => (same(c) ? citation : c))
}

export function useChat(): Chat {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  const controllerRef = useRef<AbortController | null>(null)

  // Stop the stream (and the backend's LLM call) when the page unmounts.
  useEffect(() => () => controllerRef.current?.abort(), [])

  const send = useCallback((text: string) => {
    if (controllerRef.current) return
    const controller = new AbortController()
    controllerRef.current = controller

    const assistantId = crypto.randomUUID()
    const update = (change: (message: AssistantMessage) => AssistantMessage) =>
      setMessages((current) =>
        current.map((m) => (m.id === assistantId && m.role === 'assistant' ? change(m) : m)),
      )

    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', text },
      { id: assistantId, role: 'assistant', text: '', citations: [], status: 'streaming' },
    ])
    setIsStreaming(true)

    const run = async () => {
      let finished = false
      try {
        const events = postSse(
          '/api/chat/stream',
          { message: text, conversation_id: getConversationId() },
          controller.signal,
        )
        for await (const { event, data } of events) {
          if (event === 'token') update((m) => ({ ...m, text: m.text + data.text }))
          else if (event === 'citation')
            update((m) => ({ ...m, citations: addCitation(m.citations, data) }))
          else if (event === 'error') {
            finished = true
            update((m) => ({ ...m, status: 'error', error: data.message }))
          } else if (event === 'done') {
            finished = true
            update((m) => ({ ...m, status: 'done' }))
          }
        }
        if (!finished) {
          update((m) => ({ ...m, status: 'error', error: 'The connection closed early.' }))
        }
      } catch (error) {
        if (controller.signal.aborted) update((m) => ({ ...m, status: 'stopped' }))
        else {
          const message = error instanceof ApiError ? error.message : "Can't reach the backend."
          update((m) => ({ ...m, status: 'error', error: message }))
        }
      } finally {
        controllerRef.current = null
        setIsStreaming(false)
      }
    }
    void run()
  }, [])

  const abort = useCallback(() => controllerRef.current?.abort(), [])

  return { messages, isStreaming, send, abort }
}
