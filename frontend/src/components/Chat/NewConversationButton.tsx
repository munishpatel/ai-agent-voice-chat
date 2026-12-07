import { PlusIcon } from '../ChatInput/icons'

export function NewConversationButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="flex items-center gap-1.5 rounded-lg px-3 py-2 text-sm transition-colors hover:bg-hover"
    >
      <PlusIcon />
      New conversation
    </button>
  )
}
