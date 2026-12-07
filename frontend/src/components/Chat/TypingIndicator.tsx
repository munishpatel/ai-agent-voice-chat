export function TypingIndicator() {
  return (
    <span role="status" aria-label="Assistant is typing" className="flex h-7 items-center gap-1">
      {[0, 150, 300].map((delay) => (
        <span
          key={delay}
          style={{ animationDelay: `${delay}ms` }}
          className="size-2 animate-bounce rounded-full bg-muted"
        />
      ))}
    </span>
  )
}
