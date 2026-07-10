// Section 1: load an audiogram (preset or uploaded JSON), call POST /audiogram,
// and visualize the derived hearing profile (threshold + gain per frequency).

import { useState, type ChangeEvent } from 'react'
import { postAudiogram } from '../api/client'
import { AUDIOGRAM_PRESETS } from '../data/presets'
import type { AudiogramRequest, HearingProfile } from '../types'
import { AudiogramChart, ChartLegend } from './AudiogramChart'
import { ClinicalReport } from './ClinicalReport'
import { ErrorBanner } from './ErrorBanner'
import { FileInput } from './FileInput'
import { PhotoAudiogramInput } from './PhotoAudiogramInput'
import { Spinner } from './Spinner'

interface Props {
  // Lift the loaded audiogram so Section 2 can offer personalized enhancement.
  onAudiogramChange: (audiogram: AudiogramRequest | null) => void
}

export function AudiogramSection({ onAudiogramChange }: Props) {
  const [audiogram, setAudiogram] = useState<AudiogramRequest | null>(null)
  const [sourceLabel, setSourceLabel] = useState<string>('')
  const [profile, setProfile] = useState<HearingProfile | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showPhoto, setShowPhoto] = useState(false)

  function selectAudiogram(next: AudiogramRequest | null, label: string) {
    setAudiogram(next)
    setSourceLabel(label)
    setProfile(null)
    setError(null)
    onAudiogramChange(next)
  }

  function handlePreset(event: ChangeEvent<HTMLSelectElement>) {
    const index = Number(event.target.value)
    if (Number.isNaN(index) || index < 0) {
      selectAudiogram(null, '')
      return
    }
    const preset = AUDIOGRAM_PRESETS[index]
    selectAudiogram(preset, preset.patient_id)
  }

  async function handleUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (!file) return
    try {
      const parsed = JSON.parse(await file.text()) as AudiogramRequest
      selectAudiogram(parsed, file.name)
    } catch {
      setError('Could not parse that file as an audiogram JSON.')
    }
  }

  async function analyze(target?: AudiogramRequest) {
    const source = target ?? audiogram
    if (!source) return
    setLoading(true)
    setError(null)
    try {
      setProfile(await postAudiogram(source))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  // Photo path: set the digitized audiogram as the loaded source and show its
  // profile immediately, reusing the exact same downstream flow as preset/JSON.
  function handlePhotoReady(request: AudiogramRequest) {
    selectAudiogram(request, 'Digitized from photo')
    setShowPhoto(false)
    void analyze(request)
  }

  return (
    <div className="section-body">
      <div className="controls">
        <label className="field">
          <span>Preset audiogram</span>
          <select onChange={handlePreset} defaultValue="-1">
            <option value="-1">— choose a synthetic audiogram —</option>
            {AUDIOGRAM_PRESETS.map((preset, i) => (
              <option key={preset.patient_id} value={i}>
                {preset.patient_id}
              </option>
            ))}
          </select>
        </label>

        <div className="field">
          <span>…or upload JSON</span>
          <FileInput accept="application/json,.json" onChange={handleUpload} />
        </div>

        <button className="primary" onClick={() => analyze()} disabled={!audiogram || loading}>
          {loading ? <Spinner label="Analyzing…" /> : 'Analyze audiogram'}
        </button>

        <button
          className="ghost"
          onClick={() => setShowPhoto((v) => !v)}
          aria-expanded={showPhoto}
        >
          {showPhoto ? 'Hide photo import' : 'Digitize from photo'}
        </button>
      </div>

      {showPhoto && <PhotoAudiogramInput onAudiogramReady={handlePhotoReady} />}

      {sourceLabel && (
        <p className="hint">
          Loaded: <strong>{sourceLabel}</strong>
          {audiogram?.description ? ` — ${audiogram.description}` : ''}
        </p>
      )}

      {error && <ErrorBanner message={error} />}

      {profile && (
        <div className="chart-panel">
          <div className="charts">
            <AudiogramChart profile={profile.right} />
            <AudiogramChart profile={profile.left} />
          </div>
          <ChartLegend />
        </div>
      )}

      <ClinicalReport profile={profile} />
    </div>
  )
}
