// Test for the digitizer -> Section 1 adapter, using a realistic detection list
// (the shape the browser pipeline produces). Runnable with Node's type stripping:
//
//     node src/digitizer/audiogramAdapter.test.ts
//
// No test runner needed; it throws on the first failed assertion.

import { adaptDetections, buildAudiogramRequest, TARGET_FREQUENCIES } from './audiogramAdapter.ts'
import type { AudiogramDetection } from './useAudiogramInference.ts'

function assert(cond: boolean, msg: string) {
  if (!cond) throw new Error('FAIL: ' + msg)
  console.log('  ok  ' + msg)
}

// A realistic separate-mode digitization (OD image + OI image), including the
// tricky cases: a duplicate, an off-band bin, a bone-conduction symbol, and a
// no-response (bilateral) symbol. One band (right @ 8000) is intentionally absent.
const detections: AudiogramDetection[] = [
  // Right ear (air conduction, O)
  { class_name: 'circle_right', confidence: 0.9, bbox: [0, 0, 1, 1], freq: 250, db: 20, side: 'OD' },
  { class_name: 'circle_right', confidence: 0.8, bbox: [0, 0, 1, 1], freq: 500, db: 25, side: 'OD' },
  { class_name: 'circle_right', confidence: 0.7, bbox: [0, 0, 1, 1], freq: 1000, db: 30, side: 'OD' },
  { class_name: 'triangle_right', confidence: 0.85, bbox: [0, 0, 1, 1], freq: 2000, db: 45, side: 'OD' }, // masked air
  { class_name: 'circle_right', confidence: 0.6, bbox: [0, 0, 1, 1], freq: 4000, db: 55, side: 'OD' },
  // Duplicate at right @ 1000 with HIGHER confidence + different dB -> should win
  { class_name: 'circle_right', confidence: 0.95, bbox: [0, 0, 1, 1], freq: 1000, db: 35, side: 'OD' },
  // Left ear (air conduction, X)
  { class_name: 'cross_left', confidence: 0.88, bbox: [0, 0, 1, 1], freq: 250, db: 15, side: 'OI' },
  { class_name: 'cross_left', confidence: 0.82, bbox: [0, 0, 1, 1], freq: 500, db: 20, side: 'OI' },
  { class_name: 'square_left', confidence: 0.8, bbox: [0, 0, 1, 1], freq: 1000, db: 35, side: 'OI' }, // masked air
  { class_name: 'cross_left', confidence: 0.75, bbox: [0, 0, 1, 1], freq: 2000, db: 40, side: 'OI' },
  { class_name: 'cross_left', confidence: 0.7, bbox: [0, 0, 1, 1], freq: 4000, db: 60, side: 'OI' },
  { class_name: 'cross_left', confidence: 0.65, bbox: [0, 0, 1, 1], freq: 8000, db: 70, side: 'OI' },
  // Cases that must NOT enter the threshold table:
  { class_name: 'circle_right', confidence: 0.5, bbox: [0, 0, 1, 1], freq: 6000, db: 62, side: 'OD' }, // off-band
  { class_name: 'bone_right', confidence: 0.9, bbox: [0, 0, 1, 1], freq: 1000, db: 10, side: 'OD' }, // bone
  { class_name: 'arrow_down', confidence: 0.9, bbox: [0, 0, 1, 1], freq: 8000, db: 120, side: 'bilateral' }, // no-response
]

console.log('adaptDetections:')
const dig = adaptDetections(detections)
const F = [...TARGET_FREQUENCIES]

assert(JSON.stringify(dig.frequencies_hz) === JSON.stringify(F), 'uses the 6 target frequencies')

// Highest-confidence duplicate wins: right @ 1000 -> 35 dB (conf 0.95), not 30.
const r1000 = dig.right[F.indexOf(1000)]
assert(r1000.db === 35 && r1000.confidence === 0.95, 'duplicate resolved by highest confidence (right@1000 -> 35 dB)')

// Masked air (triangle/square) counts as air conduction.
assert(dig.right[F.indexOf(2000)].db === 45, 'masked air (triangle_right) placed on right@2000')
assert(dig.left[F.indexOf(1000)].db === 35, 'masked air (square_left) placed on left@1000')

// Missing band stays null (right @ 8000 was never detected).
assert(dig.right[F.indexOf(8000)].db === null, 'absent band is null, not invented (right@8000)')

// Left ear fully present.
assert(dig.left.every((b) => b.db !== null), 'left ear has all 6 bands')

// Ignored: off-band 6000, bone_right, arrow_down (bilateral) — 3 total.
assert(dig.ignored.length === 3, 'exactly 3 detections ignored (off-band, bone, no-response)')
assert(dig.ignored.some((x) => x.reason === 'off-band frequency' && x.freq === 6000), 'off-band 6000 ignored')
assert(dig.ignored.some((x) => x.class_name === 'bone_right'), 'bone conduction ignored')
assert(dig.ignored.some((x) => x.class_name === 'arrow_down' && x.side === 'bilateral'), 'bilateral no-response ignored')

console.log('\nbuildAudiogramRequest:')
// With the missing right@8000, request must be null and report the gap.
const incomplete = buildAudiogramRequest(dig.frequencies_hz, dig.right.map((b) => b.db), dig.left.map((b) => b.db))
assert(incomplete.request === null, 'incomplete audiogram -> request is null')
assert(
  incomplete.missing.length === 1 && incomplete.missing[0].side === 'right' && incomplete.missing[0].freq === 8000,
  'missing band reported: right @ 8000',
)

// After the user fills right@8000, we get a well-formed request.
const rightFilled = dig.right.map((b) => b.db)
rightFilled[F.indexOf(8000)] = 65
const complete = buildAudiogramRequest(dig.frequencies_hz, rightFilled, dig.left.map((b) => b.db), {
  patient_id: 'photo-test',
})
assert(complete.request !== null, 'completed audiogram -> valid request')
assert(
  JSON.stringify(complete.request!.frequencies_hz) === JSON.stringify(F) &&
    complete.request!.right_ear_db.length === 6 &&
    complete.request!.left_ear_db.length === 6,
  'request has 6 frequencies and 6 dB values per ear',
)
assert(complete.request!.right_ear_db[F.indexOf(1000)] === 35, 'request keeps the highest-confidence value')

console.log('\nAll adapter tests passed.')
