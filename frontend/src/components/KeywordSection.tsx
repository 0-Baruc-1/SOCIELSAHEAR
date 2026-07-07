// Section 3: upload audio + define text keywords, call POST /keywords, and show
// the full transcript with keywords highlighted plus a list of detections with
// timestamps. Includes the enhance_first toggle (spot on the enhanced audio).

import { useState } from 'react'
import { postKeywords } from '../api/client'
import type { KeywordsResult } from '../types'
import { ErrorBanner } from './ErrorBanner'
import { FileInput } from './FileInput'
import { Spinner } from './Spinner'
import { formatTime, highlightParts, keywordTokenSet } from '../utils'

export function KeywordSection() {
  const [file, setFile] = useState<File | null>(null)
  const [keywords, setKeywords] = useState<string[]>([])
  const [draft, setDraft] = useState('')
  const [enhanceFirst, setEnhanceFirst] = useState(false)
  const [result, setResult] = useState<KeywordsResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  function addKeyword() {
    const value = draft.trim()
    if (value && !keywords.includes(value)) {
      setKeywords([...keywords, value])
    }
    setDraft('')
  }

  function removeKeyword(word: string) {
    setKeywords(keywords.filter((k) => k !== word))
  }

  async function spot() {
    if (!file || keywords.length === 0) return
    setLoading(true)
    setError(null)
    try {
      setResult(await postKeywords(file, keywords, enhanceFirst))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const tokens = keywordTokenSet(keywords)

  return (
    <div className="section-body">
      <div className="controls">
        <div className="field">
          <span>Audio file (wav / m4a / mp3)</span>
          <FileInput
            accept="audio/*,.m4a,.wav,.mp3"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
        </div>

        <label className="field">
          <span>Add a keyword</span>
          <span className="keyword-input">
            <input
              type="text"
              value={draft}
              placeholder="e.g. maría"
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault()
                  addKeyword()
                }
              }}
            />
            <button onClick={addKeyword} disabled={!draft.trim()}>
              Add
            </button>
          </span>
        </label>

        <label className="toggle">
          <input
            type="checkbox"
            checked={enhanceFirst}
            onChange={(e) => setEnhanceFirst(e.target.checked)}
          />
          <span>Enhance first (transcribe the denoised audio)</span>
        </label>

        <button className="primary" onClick={spot} disabled={!file || keywords.length === 0 || loading}>
          {loading ? <Spinner label="Transcribing…" /> : 'Spot keywords'}
        </button>
      </div>

      {keywords.length > 0 && (
        <div className="chips">
          {keywords.map((word) => (
            <span key={word} className="chip">
              {word}
              <button aria-label={`Remove ${word}`} onClick={() => removeKeyword(word)}>
                ×
              </button>
            </span>
          ))}
        </div>
      )}

      {error && <ErrorBanner message={error} />}

      {result && (
        <div className="results">
          <div className="transcript">
            <h4>Transcript ({result.transcript.language})</h4>
            {result.transcript.segments.map((seg, i) => (
              <p key={i} className="segment">
                <span className="segment-time">[{formatTime(seg.start)}]</span>{' '}
                {highlightParts(seg.text, tokens).map((part, j) =>
                  part.mark ? <mark key={j}>{part.text}</mark> : <span key={j}>{part.text}</span>,
                )}
              </p>
            ))}
          </div>

          <div className="detections">
            <h4>Detections ({result.detections.length})</h4>
            {result.detections.length === 0 ? (
              <p className="hint">No keywords found in the audio.</p>
            ) : (
              <ul>
                {result.detections.map((det, i) => (
                  <li key={i} className="detection">
                    <div className="detection-top">
                      <span className="detection-keyword">{det.keyword}</span>
                      <span className="detection-time">
                        {formatTime(det.start)}–{formatTime(det.end)}
                      </span>
                    </div>
                    <div className="detection-match">“{det.matched_text}”</div>
                    {det.confidence !== null && (
                      <div className="conf" title={`confidence ${Math.round(det.confidence * 100)}%`}>
                        <span className="conf-track">
                          <span
                            className="conf-fill"
                            style={{ width: `${Math.round(det.confidence * 100)}%` }}
                          />
                        </span>
                        <span className="conf-val">{Math.round(det.confidence * 100)}%</span>
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
