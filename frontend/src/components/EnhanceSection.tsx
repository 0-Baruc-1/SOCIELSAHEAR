// Section 2: upload audio, call POST /enhance, and compare BEFORE (original) vs
// AFTER (enhanced) with two separate audio players. An optional toggle applies
// audiogram-conditioned enhancement using the audiogram from Section 1.

import { useEffect, useState, type ChangeEvent } from 'react'
import { postEnhance } from '../api/client'
import type { AudiogramRequest } from '../types'
import { ErrorBanner } from './ErrorBanner'
import { FileInput } from './FileInput'
import { Spinner } from './Spinner'
import { Waveform } from './Waveform'

interface Props {
  audiogram: AudiogramRequest | null
}

export function EnhanceSection({ audiogram }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [originalUrl, setOriginalUrl] = useState<string | null>(null)
  const [enhancedUrl, setEnhancedUrl] = useState<string | null>(null)
  const [personalized, setPersonalized] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Revoke object URLs on change/unmount to avoid leaks.
  useEffect(() => () => {
    if (originalUrl) URL.revokeObjectURL(originalUrl)
  }, [originalUrl])
  useEffect(() => () => {
    if (enhancedUrl) URL.revokeObjectURL(enhancedUrl)
  }, [enhancedUrl])

  function handleFile(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null
    setFile(selected)
    setError(null)
    setEnhancedUrl(null)
    setOriginalUrl(selected ? URL.createObjectURL(selected) : null)
  }

  async function enhance() {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const usePersonalized = personalized && audiogram !== null
      const blob = await postEnhance(file, usePersonalized ? { audiogram: audiogram!, ear: 'right' } : {})
      setEnhancedUrl(URL.createObjectURL(blob))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="section-body">
      <div className="controls">
        <div className="field">
          <span>Audio file (wav / m4a / mp3)</span>
          <FileInput accept="audio/*,.m4a,.wav,.mp3" onChange={handleFile} />
        </div>

        <label className={`toggle ${audiogram ? '' : 'toggle-disabled'}`}>
          <input
            type="checkbox"
            checked={personalized && audiogram !== null}
            disabled={!audiogram}
            onChange={(e) => setPersonalized(e.target.checked)}
          />
          <span>
            Personalize by audiogram
            {!audiogram && <em> (load an audiogram in section 1 first)</em>}
          </span>
        </label>

        <button className="primary" onClick={enhance} disabled={!file || loading}>
          {loading ? <Spinner label="Enhancing…" /> : 'Enhance'}
        </button>
      </div>

      {error && <ErrorBanner message={error} />}

      <div className="players">
        <div className="player player-before">
          <span className="player-tag">Before · original</span>
          {originalUrl ? (
            <>
              <Waveform url={originalUrl} variant="before" />
              <audio controls src={originalUrl} />
            </>
          ) : (
            <p className="hint">Select an audio file to begin.</p>
          )}
        </div>
        <div className="player player-after">
          <span className="player-tag player-tag-after">
            After · enhanced{personalized && audiogram ? ' · personalized' : ''}
          </span>
          {enhancedUrl ? (
            <>
              <Waveform url={enhancedUrl} variant="after" />
              <audio controls src={enhancedUrl} />
              <a className="download" href={enhancedUrl} download="enhanced.wav">
                Download WAV
              </a>
            </>
          ) : (
            <p className="hint">The enhanced audio will appear here.</p>
          )}
        </div>
      </div>
    </div>
  )
}
