// Synthetic audiogram presets, mirrored from data/ so the demo works without an
// upload. Uploading a JSON file with the same shape works too.

import type { AudiogramRequest } from '../types'

export const AUDIOGRAM_PRESETS: AudiogramRequest[] = [
  {
    patient_id: 'synthetic-normal',
    description: 'Normal hearing across all bands.',
    frequencies_hz: [250, 500, 1000, 2000, 4000, 8000],
    right_ear_db: [10, 10, 5, 10, 15, 15],
    left_ear_db: [5, 10, 10, 10, 10, 20],
  },
  {
    patient_id: 'synthetic-high-frequency-loss',
    description: 'Sloping high-frequency loss (presbycusis / noise-induced pattern).',
    frequencies_hz: [250, 500, 1000, 2000, 4000, 8000],
    right_ear_db: [15, 20, 30, 45, 60, 70],
    left_ear_db: [10, 20, 35, 50, 65, 75],
  },
  {
    patient_id: 'synthetic-flat-moderate',
    description: 'Flat moderate loss (~50 dB HL across all bands).',
    frequencies_hz: [250, 500, 1000, 2000, 4000, 8000],
    right_ear_db: [50, 50, 55, 50, 55, 50],
    left_ear_db: [45, 50, 50, 55, 50, 55],
  },
  {
    patient_id: 'synthetic-severe-asymmetric',
    description: 'Asymmetric loss: severe-to-profound right ear, moderate left ear.',
    frequencies_hz: [250, 500, 1000, 2000, 4000, 8000],
    right_ear_db: [60, 70, 80, 85, 95, 100],
    left_ear_db: [40, 45, 55, 60, 65, 70],
  },
]
