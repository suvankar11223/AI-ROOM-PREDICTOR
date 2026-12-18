import { afterEach, describe, expect, it, vi } from 'vitest'
import { checkApiHealth, predictRoomType, resolveApiBaseUrl } from './api'

const sampleListing = {
  neighbourhood_group: 'Manhattan',
  neighbourhood: 'Midtown',
  latitude: 40.7549,
  longitude: -73.984,
  price: 180,
  minimum_nights: 2,
  availability_365: 120,
  calculated_host_listings_count: 1,
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('resolveApiBaseUrl', () => {
  it('strips trailing slashes from configured URL', () => {
    expect(resolveApiBaseUrl('https://api.staywise.example.com///', false)).toBe(
      'https://api.staywise.example.com'
    )
  })

  it('defaults to localhost in development and same-origin in production', () => {
    expect(resolveApiBaseUrl(undefined, true)).toBe('http://127.0.0.1:8000')
    expect(resolveApiBaseUrl('', false)).toBe('')
  })
})

describe('API client functions', () => {
  it('checks API health successfully', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ status: 'ok', models_loaded: true }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      )
    )

    const result = await checkApiHealth()
    expect(result.models_loaded).toBe(true)
    expect(result.status).toBe('ok')
  })

  it('surfaces backend error detail on rejected prediction', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: 'reviews_per_month is required' }), {
          status: 422,
          headers: { 'Content-Type': 'application/json' },
        })
      )
    )

    await expect(predictRoomType('with_reviews', sampleListing)).rejects.toThrow(
      'reviews_per_month is required'
    )
  })
})
