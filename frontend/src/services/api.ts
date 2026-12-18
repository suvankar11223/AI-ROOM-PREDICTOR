export type PredictionMode = 'without_reviews' | 'with_reviews'

export interface ListingFeatures {
  neighbourhood_group: string
  neighbourhood: string
  latitude: number
  longitude: number
  price: number
  minimum_nights: number
  availability_365: number
  calculated_host_listings_count: number
  number_of_reviews?: number | null
  reviews_per_month?: number | null
}

export interface PredictionResponse {
  predicted_room_type: string
  predicted_class_probability: number
  probabilities: Record<string, number>
  mode: PredictionMode
  model_version: string
  disclaimer: string
}

export interface HealthResponse {
  status: string
  models_loaded: boolean
  version?: string
  environment?: string
}

export function resolveApiBaseUrl(
  configuredUrl: string | undefined = import.meta.env.VITE_API_BASE_URL,
  isDev: boolean = import.meta.env.DEV
): string {
  const trimmed = configuredUrl?.trim()
  if (trimmed) {
    return trimmed.replace(/\/+$/, '')
  }
  return isDev ? 'http://127.0.0.1:8000' : ''
}

const API_BASE_URL = resolveApiBaseUrl()

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<Response> {
  const controller = new AbortController()
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs)
  const externalSignal = init.signal
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort()
    } else {
      externalSignal.addEventListener('abort', () => controller.abort(), { once: true })
    }
  }
  try {
    return await fetch(url, { ...init, signal: controller.signal })
  } finally {
    globalThis.clearTimeout(timer)
  }
}

export async function checkApiHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/api/v1/health`,
    { method: 'GET', signal },
    10000
  )
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}.`)
  }
  return response.json() as Promise<HealthResponse>
}

export async function predictRoomType(
  mode: PredictionMode,
  listing: ListingFeatures
): Promise<PredictionResponse> {
  const response = await fetchWithTimeout(
    `${API_BASE_URL}/api/v1/predict`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, listing }),
    },
    15000
  )

  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = payload?.detail
    const message =
      typeof detail === 'string'
        ? detail
        : 'Prediction request rejected. Check the input values.'
    throw new Error(message)
  }

  return payload as PredictionResponse
}
