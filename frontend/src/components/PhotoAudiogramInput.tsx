// Section 1 — third input source: digitize an audiogram from a photo.
//
// Flow: upload OD + OI photos -> run the in-browser ONNX digitizer -> adapt to
// the 6-band format -> let the user REVIEW/EDIT the values (clinical assistance;
// the human validates) -> emit an AudiogramRequest, exactly like preset/JSON.
// Everything downstream (chart, Section 2) is reused unchanged.

import { useState } from 'react'
import { useAudiogramInference } from '../digitizer/useAudiogramInference'
import {
  adaptDetections,
  buildAudiogramRequest,
  TARGET_FREQUENCIES,
  type DigitizedAudiogram,
} from '../digitizer/audiogramAdapter'
import type { AudiogramRequest } from '../types'
import { ErrorBanner } from './ErrorBanner'
import { FileInput } from './FileInput'
import { Spinner } from './Spinner'

interface Props {
  onAudiogramReady: (request: AudiogramRequest) => void
}

function formatFreq(hz: number): string {
  return hz >= 1000 ? `${hz / 1000}k` : String(hz)
}

export function PhotoAudiogramInput({ onAudiogramReady }: Props) {
  const { analyze, isAnalyzing } = useAudiogramInference()
  const [od, setOd] = useState<File | null>(null)
  const [oi, setOi] = useState<File | null>(null)
  const [digitized, setDigitized] = useState<DigitizedAudiogram | null>(null)
  const [rightVals, setRightVals] = useState<string[]>([])
  const [leftVals, setLeftVals] = useState<string[]>([])
  const [error, setError] = useState<string | null>(null)

  async function digitize() {
    setError(null)
    setDigitized(null)
    try {
      const result = await analyze('separate', { od: od ?? undefined, oi: oi ?? undefined })
      const dig = adaptDetections(result.allDetections)
      setDigitized(dig)
      setRightVals(dig.right.map((b) => (b.db === null ? '' : String(b.db))))
      setLeftVals(dig.left.map((b) => (b.db === null ? '' : String(b.db))))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  function edit(side: 'right' | 'left', index: number, value: string) {
    const setter = side === 'right' ? setRightVals : setLeftVals
    setter((prev) => {
      const next = [...prev]
      next[index] = value
      return next
    })
  }

  function useAudiogram() {
    if (!digitized) return
    const toNums = (arr: string[]) => arr.map((s) => (s.trim() === '' ? null : Number(s)))
    const { request, missing } = buildAudiogramRequest(
      digitized.frequencies_hz,
      toNums(rightVals),
      toNums(leftVals),
    )
    if (!request) {
      setError(
        `Fill or fix ${missing.length} band(s) before continuing: ` +
          missing.map((m) => `${m.side === 'right' ? 'OD' : 'OI'} ${formatFreq(m.freq)}Hz`).join(', '),
      )
      return
    }
    setError(null)
    onAudiogramReady(request)
  }

  const canDigitize = (!!od || !!oi) && !isAnalyzing
  const freqs = digitized?.frequencies_hz ?? [...TARGET_FREQUENCIES]

  return (
    <div className="digitizer-panel">
      <p className="digitizer-heading">
        Digitize from photo <span className="badge-beta">separate: OD + OI</span>
      </p>

      <div className="controls">
        <div className="field">
          <span>Right ear photo (OD)</span>
          <FileInput accept="image/*" onChange={(e) => setOd(e.target.files?.[0] ?? null)} />
        </div>
        <div className="field">
          <span>Left ear photo (OI)</span>
          <FileInput accept="image/*" onChange={(e) => setOi(e.target.files?.[0] ?? null)} />
        </div>
        <button className="primary" onClick={digitize} disabled={!canDigitize}>
          {isAnalyzing ? <Spinner label="Digitizing…" /> : 'Digitize'}
        </button>
      </div>

      {error && <ErrorBanner message={error} />}

      {digitized && (
        <div className="review">
          <p className="hint">
            Review the detected thresholds and correct any mistakes before using them. Empty cells
            were not detected — fill them in. This is assistance; you validate the values.
          </p>

          <table className="review-table">
            <thead>
              <tr>
                <th>Freq (Hz)</th>
                <th>Right (OD) dB</th>
                <th>Left (OI) dB</th>
              </tr>
            </thead>
            <tbody>
              {freqs.map((freq, i) => (
                <tr key={freq}>
                  <td className="review-freq">{formatFreq(freq)}</td>
                  <td>
                    <ReviewCell
                      value={rightVals[i] ?? ''}
                      confidence={digitized.right[i].confidence}
                      onChange={(v) => edit('right', i, v)}
                    />
                  </td>
                  <td>
                    <ReviewCell
                      value={leftVals[i] ?? ''}
                      confidence={digitized.left[i].confidence}
                      onChange={(v) => edit('left', i, v)}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {digitized.ignored.length > 0 && (
            <p className="hint">
              {digitized.ignored.length} detection(s) not used (off-band frequency, bone conduction,
              or no-response markers).
            </p>
          )}

          <button className="primary" onClick={useAudiogram}>
            Use this audiogram
          </button>
        </div>
      )}
    </div>
  )
}

interface ReviewCellProps {
  value: string
  confidence: number | null
  onChange: (value: string) => void
}

function ReviewCell({ value, confidence, onChange }: ReviewCellProps) {
  const empty = value.trim() === ''
  return (
    <span className="review-cell">
      <input
        type="number"
        className={`review-input ${empty ? 'review-missing' : ''}`}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="—"
      />
      <span className="review-conf">
        {confidence === null ? (empty ? 'missing' : 'manual') : `${Math.round(confidence * 100)}%`}
      </span>
    </span>
  )
}
