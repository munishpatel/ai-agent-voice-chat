import { useEffect, useState } from 'react'
import { ApiError, apiFetch } from '../lib/api'

type ServiceName = 'anthropic' | 'qdrant' | 'langfuse' | 'elevenlabs'
type ServiceStatus = 'configured' | 'missing'

interface HealthResponse {
  status: 'ok'
  model: string
  services: Record<ServiceName, ServiceStatus>
}

type BackendHealth =
  | { state: 'loading' }
  | { state: 'error'; message: string }
  | { state: 'connected'; health: HealthResponse }

export function useBackendHealth(): BackendHealth {
  const [result, setResult] = useState<BackendHealth>({ state: 'loading' })

  useEffect(() => {
    const controller = new AbortController()

    const load = async () => {
      try {
        const health = await apiFetch<HealthResponse>('/api/health', {
          signal: controller.signal,
        })
        setResult({ state: 'connected', health })
      } catch (error) {
        if (controller.signal.aborted) return
        const message =
          error instanceof ApiError ? error.message : "Can't reach the backend"
        setResult({ state: 'error', message })
      }
    }

    void load()
    return () => controller.abort()
  }, [])

  return result
}
