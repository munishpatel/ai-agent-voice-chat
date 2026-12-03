/** A request failure whose message can be shown to the user. */
export class ApiError extends Error {}

/** Fetches JSON from the backend. `path` starts with a slash, e.g. `/api/health`. */
export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const baseUrl = import.meta.env.VITE_API_BASE_URL
  if (!baseUrl) throw new ApiError('VITE_API_BASE_URL is not set')

  const response = await fetch(`${baseUrl.replace(/\/+$/, '')}${path}`, init)
  if (!response.ok) throw new ApiError(`Backend returned ${response.status}`)

  return (await response.json()) as T
}
