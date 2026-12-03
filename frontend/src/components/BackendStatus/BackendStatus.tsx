import { useBackendHealth } from '../../hooks/useBackendHealth'

const SERVICES = [
  { id: 'anthropic', label: 'Anthropic' },
  { id: 'qdrant', label: 'Qdrant' },
  { id: 'langfuse', label: 'Langfuse' },
  { id: 'elevenlabs', label: 'ElevenLabs' },
] as const

const INDICATORS = {
  loading: { label: 'Connecting…', dot: 'animate-pulse bg-muted' },
  error: { label: 'Backend unavailable', dot: 'bg-red-600' },
  connected: { label: 'Backend connected', dot: 'bg-green-600' },
} as const

export function BackendStatus() {
  const result = useBackendHealth()
  const { label, dot } = INDICATORS[result.state]

  return (
    <div role="status" className="flex flex-col gap-2 text-sm">
      <p className="flex items-center gap-2 font-semibold">
        <span aria-hidden="true" className={`size-2.5 shrink-0 rounded-full ${dot}`} />
        {label}
      </p>

      {result.state === 'error' && <p className="text-muted">{result.message}</p>}

      {result.state === 'connected' && (
        <>
          <p className="break-words text-muted">{result.health.model}</p>
          <ul className="flex flex-col gap-1">
            {SERVICES.map(({ id, label: name }) => (
              <li key={id} className="flex justify-between gap-2">
                <span>{name}</span>
                <span
                  className={
                    result.health.services[id] === 'missing' ? 'text-red-600' : 'text-muted'
                  }
                >
                  {result.health.services[id]}
                </span>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  )
}
