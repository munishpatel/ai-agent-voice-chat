import { useState, type FormEvent, type KeyboardEvent } from 'react'
import { ChevronDownIcon, MicIcon, PlusIcon, StopIcon, WaveformIcon } from './icons'

interface ChatInputProps {
  placeholder?: string
  onSubmit?: (message: string) => void
  /** While true, sending is disabled and a Stop button calls `onStop`. */
  isStreaming?: boolean
  onStop?: () => void
}

const iconButtonBase =
  'grid h-9 place-items-center text-composer-icon transition-colors hover:bg-composer-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-composer-icon'
const iconButton = `${iconButtonBase} w-9 rounded-full`
const compactIconButton = `${iconButtonBase} w-6 rounded-lg`

export function ChatInput({
  placeholder = 'How can I help you today?',
  onSubmit,
  isStreaming = false,
  onStop,
}: ChatInputProps) {
  const [message, setMessage] = useState('')

  const submit = () => {
    const trimmed = message.trim()
    if (!trimmed || isStreaming) return
    onSubmit?.(trimmed)
    setMessage('')
  }

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    submit()
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      submit()
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="flex w-full max-w-285 flex-col gap-3 rounded-3xl border border-composer-border bg-composer px-4 pt-4 pb-3 shadow-[0_4px_24px_rgb(0_0_0/0.12)]"
    >
      <textarea
        value={message}
        placeholder={placeholder}
        aria-label="Message"
        rows={2}
        onChange={(event) => setMessage(event.target.value)}
        onKeyDown={handleKeyDown}
        className="min-h-12 w-full resize-none bg-transparent px-3 py-1 text-lg text-composer-text outline-none placeholder:text-composer-placeholder"
      />

      <div className="flex items-center justify-between">
        <button type="button" aria-label="Add attachment" className={iconButton}>
          <PlusIcon />
        </button>

        <div className="flex items-center gap-3">
          <div className="flex items-center">
            <button type="button" aria-label="Dictate" className={iconButton}>
              <MicIcon />
            </button>
            <button
              type="button"
              aria-label="Select microphone"
              className={compactIconButton}
            >
              <ChevronDownIcon />
            </button>
          </div>

          {isStreaming ? (
            <button type="button" aria-label="Stop" onClick={onStop} className={iconButton}>
              <StopIcon />
            </button>
          ) : (
            <button type="button" aria-label="Start voice mode" className={iconButton}>
              <WaveformIcon />
            </button>
          )}
        </div>
      </div>
    </form>
  )
}
