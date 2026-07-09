// Adapter: digitizer output (flat detections) -> Section 1 audiogram format.
//
// The digitizer emits a flat list of AudiogramDetection { class_name, confidence,
// bbox, freq, db, side }. Section 1 / the /audiogram endpoint consume an
// AudiogramRequest with thresholds (dB HL) per frequency for each ear, on a fixed
// 6-band grid. This module bridges the two.
//
// Rules (documented on purpose — this is clinical assistance, values are not
// invented):
//   - Frequency grid: keep only the 6 bands Section 1 uses (250/500/1k/2k/4k/8k).
//     The digitizer's other bins (125/750/1500/3000/6000) are dropped -> `ignored`.
//   - Ear assignment: by symbol class, using AIR-CONDUCTION thresholds only, since
//     that is what the hearing profile needs:
//       right ear: circle_right (O, unmasked), triangle_right (△, masked)
//       left  ear: cross_left  (X, unmasked), square_left  (□, masked)
//     Bone conduction (bone_*, bracket_*), no-response (arrow_down), LDL/UCL and
//     tbm* are NOT air-conduction thresholds -> reported in `ignored`, never placed.
//     This also covers 'bilateral'/ambiguous detections (arrow_down, ldl_ucl):
//     they are not ear-specific thresholds, so they go to `ignored`.
//   - Duplicates: if several detections map to the same (ear, frequency), keep the
//     HIGHEST-CONFIDENCE one.
//   - Missing: a band with no detection stays `null` (explicitly absent) — never
//     guessed. The user fills/validates it before use.

import type { AudiogramDetection } from './useAudiogramInference'
import type { AudiogramRequest } from '../types'

// The 6 audiometric bands Section 1 / the backend use.
export const TARGET_FREQUENCIES = [250, 500, 1000, 2000, 4000, 8000] as const

const RIGHT_AIR = new Set(['circle_right', 'triangle_right'])
const LEFT_AIR = new Set(['cross_left', 'square_left'])

export interface DigitizedBand {
  db: number | null
  confidence: number | null
  class_name: string | null
}

export interface IgnoredDetection {
  class_name: string
  freq: number
  side: string
  reason: string
}

export interface DigitizedAudiogram {
  frequencies_hz: number[] // == TARGET_FREQUENCIES
  right: DigitizedBand[] // one entry per frequency (null db = absent)
  left: DigitizedBand[]
  ignored: IgnoredDetection[] // detections not placed in the threshold table
}

function emptyBand(): DigitizedBand {
  return { db: null, confidence: null, class_name: null }
}

/** Convert flat detections into a per-ear, per-band digitized audiogram. */
export function adaptDetections(detections: AudiogramDetection[]): DigitizedAudiogram {
  const frequencies_hz: number[] = [...TARGET_FREQUENCIES]
  const right = frequencies_hz.map(emptyBand)
  const left = frequencies_hz.map(emptyBand)
  const ignored: IgnoredDetection[] = []

  for (const d of detections) {
    const idx = frequencies_hz.indexOf(d.freq)
    if (idx === -1) {
      ignored.push({ class_name: d.class_name, freq: d.freq, side: d.side, reason: 'off-band frequency' })
      continue
    }

    let bands: DigitizedBand[]
    if (RIGHT_AIR.has(d.class_name)) bands = right
    else if (LEFT_AIR.has(d.class_name)) bands = left
    else {
      ignored.push({
        class_name: d.class_name,
        freq: d.freq,
        side: d.side,
        reason: 'not an air-conduction threshold',
      })
      continue
    }

    const cell = bands[idx]
    if (cell.confidence === null || d.confidence > cell.confidence) {
      bands[idx] = { db: d.db, confidence: d.confidence, class_name: d.class_name }
    }
  }

  return { frequencies_hz, right, left, ignored }
}

export interface MissingBand {
  side: 'right' | 'left'
  freq: number
}

export interface BuildResult {
  request: AudiogramRequest | null // null if any band is missing/invalid
  missing: MissingBand[]
}

// Plausible dB HL bounds (must match the backend's validation range).
const MIN_DB = -10
const MAX_DB = 120

/**
 * Build a strict AudiogramRequest from final per-ear values. Any missing or
 * out-of-range band leaves request=null and is reported in `missing`, so the UI
 * can require the user to fill/fix it before sending downstream.
 */
export function buildAudiogramRequest(
  frequencies_hz: number[],
  right: (number | null)[],
  left: (number | null)[],
  meta?: { patient_id?: string; description?: string },
): BuildResult {
  const missing: MissingBand[] = []
  const check = (values: (number | null)[], side: 'right' | 'left') => {
    values.forEach((v, i) => {
      if (v === null || Number.isNaN(v) || v < MIN_DB || v > MAX_DB) {
        missing.push({ side, freq: frequencies_hz[i] })
      }
    })
  }
  check(right, 'right')
  check(left, 'left')

  if (missing.length > 0) return { request: null, missing }

  return {
    request: {
      patient_id: meta?.patient_id ?? 'digitized-photo',
      description: meta?.description ?? 'Digitized from audiogram photo',
      frequencies_hz,
      right_ear_db: right as number[],
      left_ear_db: left as number[],
    },
    missing: [],
  }
}
