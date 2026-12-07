const STORAGE_KEY = 'brightwave.conversation_id'

/** The conversation id for this browser, created on first use and kept in localStorage. */
export function getConversationId(): string {
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved) return saved

  const id = crypto.randomUUID()
  localStorage.setItem(STORAGE_KEY, id)
  return id
}
