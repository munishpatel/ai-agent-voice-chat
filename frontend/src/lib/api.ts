/** A request failure whose message can be shown to the user. */
export class ApiError extends Error {}

/** The backend URL for `path`, which starts with a slash, e.g. `/api/health`. */
export function apiUrl(path: string): string {
  const baseUrl = import.meta.env.VITE_API_BASE_URL
  if (!baseUrl) throw new ApiError('VITE_API_BASE_URL is not set')
  return `${baseUrl.replace(/\/+$/, '')}${path}`
}

/** Fetches JSON from the backend. */
export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init)
  if (!response.ok) throw new ApiError(`Backend returned ${response.status}`)

  return (await response.json()) as T
}
