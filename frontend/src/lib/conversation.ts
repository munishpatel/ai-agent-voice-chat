import { apiFetch } from './api'
import type { ChatEventMap } from './sse'

const STORAGE_KEY = 'brightwave.conversation_id'

/** The conversation id for this browser, created on first use and kept in localStorage. */
export function getConversationId(): string {
  return localStorage.getItem(STORAGE_KEY) ?? startNewConversation()
}

/** Replaces the stored conversation id with a new one and returns it. */
export function startNewConversation(): string {
  const id = crypto.randomUUID()
  localStorage.setItem(STORAGE_KEY, id)
  return id
}

/** One stored message, as GET /api/conversations/{id} returns it. */
export interface HistoryMessage {
  role: 'user' | 'assistant'
  text: string
  citations: ChatEventMap['citation'][]
}

/** The conversation so far, oldest first. Empty if the backend doesn't know the id. */
export function fetchHistory(conversationId: string, signal: AbortSignal) {
  return apiFetch<HistoryMessage[]>(
    `/api/conversations/${encodeURIComponent(conversationId)}`,
    { signal },
  )
}
