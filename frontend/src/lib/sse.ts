import { ApiError, apiUrl } from './api'

/** Every event of the SSE protocol in CLAUDE.md, keyed by event name. */
export interface ChatEventMap {
  conversation: { conversation_id: string }
  step: {
    id: string
    name: string
    status: 'running' | 'done' | 'error'
    detail?: Record<string, unknown> | null
  }
  tool_start: { id: string; name: string; args: Record<string, unknown> }
  tool_end: { id: string; name: string; ok: boolean; summary: string; duration_ms: number }
  citation: { doc_id: string | null; section: string | null; score: number }
  token: { text: string }
  escalation: { reason: string; summary: string; eta: string }
  metrics: Record<string, unknown>
  trace: Record<string, unknown>
  error: { code: string; message: string; retryable: boolean }
  done: { message_id: string }
}

export type ChatEventName = keyof ChatEventMap

export type ChatEvent = {
  [Name in ChatEventName]: { event: Name; data: ChatEventMap[Name] }
}[ChatEventName]

const EVENT_NAMES = new Set<string>([
  'conversation',
  'step',
  'tool_start',
  'tool_end',
  'citation',
  'token',
  'escalation',
  'metrics',
  'trace',
  'error',
  'done',
])

function isEventName(name: string): name is ChatEventName {
  return EVENT_NAMES.has(name)
}

/** Parses one SSE block (the lines between blank lines). Unknown events are skipped. */
function parseBlock(block: string): ChatEvent | null {
  let name = 'message'
  const data: string[] = []
  for (const line of block.split('\n')) {
    if (line === '' || line.startsWith(':')) continue
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    const value = colon === -1 ? '' : line.slice(colon + 1).replace(/^ /, '')
    if (field === 'event') name = value
    else if (field === 'data') data.push(value)
  }
  if (!isEventName(name) || data.length === 0) return null
  // The backend validates every payload with pydantic, so the shape matches its event name.
  return { event: name, data: JSON.parse(data.join('\n')) } as ChatEvent
}

/** Yields the events of a `text/event-stream` body as they arrive. */
export async function* parseSseStream(body: ReadableStream<Uint8Array>): AsyncGenerator<ChatEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      // `stream: true` keeps a multi-byte character split across chunks intact.
      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n?/g, '\n')
      let end: number
      while ((end = buffer.indexOf('\n\n')) !== -1) {
        const event = parseBlock(buffer.slice(0, end))
        buffer = buffer.slice(end + 2)
        if (event) yield event
      }
    }
  } finally {
    reader.releaseLock()
  }
}

/** POSTs `body` as JSON and yields the SSE events of the response. */
export async function* postSse(
  path: string,
  body: unknown,
  signal: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const response = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok || !response.body) throw new ApiError(`Backend returned ${response.status}`)
  yield* parseSseStream(response.body)
}
