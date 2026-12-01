interface PlaceholderPageProps {
  title: string
}

export function PlaceholderPage({ title }: PlaceholderPageProps) {
  return (
    <div className="flex h-full items-center justify-center px-16 py-8">
      <p className="text-lg text-muted">{title} is coming soon.</p>
    </div>
  )
}
