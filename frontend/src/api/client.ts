// Centralized API client. Every component talks to the backend through here, so
// the base URL and error handling live in one place.

import type {
  AudiogramRequest,
  HearingProfile,
  KeywordsResult,
  ReportResult,
  Transcript,
} from '../types'

// Allow overriding via VITE_API_URL; default to the local backend.
const BASE_URL =
  (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000'

/** Turn a failed Response into a readable Error (unwrapping FastAPI's `detail`). */
async function toError(response: Response): Promise<Error> {
  let message = `${response.status} ${response.statusText}`
  try {
    const body = await response.json()
    if (typeof body.detail === 'string') {
      message = body.detail
    } else if (Array.isArray(body.detail)) {
      message = body.detail.map((d: { msg?: string }) => d.msg ?? String(d)).join('; ')
    }
  } catch {
    // Non-JSON error body; keep the status line.
  }
  return new Error(message)
}

export async function getHealth(): Promise<boolean> {
  try {
    const response = await fetch(`${BASE_URL}/health`)
    return response.ok
  } catch {
    return false
  }
}

export async function postAudiogram(request: AudiogramRequest): Promise<HearingProfile> {
  const response = await fetch(`${BASE_URL}/audiogram`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  })
  if (!response.ok) throw await toError(response)
  return response.json()
}

export interface EnhanceOptions {
  // When provided, the backend derives band gains from this audiogram and applies
  // audiogram-conditioned enhancement instead of generic enhancement.
  audiogram?: AudiogramRequest
  ear?: 'right' | 'left'
}

/** Returns the enhanced audio as a Blob (WAV) for playback/download. */
export async function postEnhance(file: File, options: EnhanceOptions = {}): Promise<Blob> {
  const form = new FormData()
  form.append('file', file)
  if (options.audiogram) {
    form.append('audiogram', JSON.stringify(options.audiogram))
    form.append('ear', options.ear ?? 'right')
  }
  const response = await fetch(`${BASE_URL}/enhance`, { method: 'POST', body: form })
  if (!response.ok) throw await toError(response)
  return response.blob()
}

export async function postTranscribe(file: File, enhanceFirst: boolean): Promise<Transcript> {
  const form = new FormData()
  form.append('file', file)
  form.append('enhance_first', String(enhanceFirst))
  const response = await fetch(`${BASE_URL}/transcribe`, { method: 'POST', body: form })
  if (!response.ok) throw await toError(response)
  return response.json()
}

export async function postKeywords(
  file: File,
  keywords: string[],
  enhanceFirst: boolean,
): Promise<KeywordsResult> {
  const form = new FormData()
  form.append('file', file)
  form.append('keywords', JSON.stringify(keywords))
  form.append('enhance_first', String(enhanceFirst))
  const response = await fetch(`${BASE_URL}/keywords`, { method: 'POST', body: form })
  if (!response.ok) throw await toError(response)
  return response.json()
}

/** Generate a Spanish clinical report draft from the hearing profile. */
export async function postReport(profile: HearingProfile): Promise<ReportResult> {
  const response = await fetch(`${BASE_URL}/report`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      patient_id: profile.patient_id,
      right: profile.right,
      left: profile.left,
    }),
  })
  if (!response.ok) throw await toError(response)
  return response.json()
}
