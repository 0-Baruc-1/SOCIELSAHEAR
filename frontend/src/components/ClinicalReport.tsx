// Clinical report generator (Section 1). Calls POST /report (Gemma via Fireworks)
// with the analyzed hearing profile and shows a Spanish draft the audiologist
// validates. A new feature — it does not touch the audio pipeline.

import { useState } from 'react'
import { postReport } from '../api/client'
import type { HearingProfile, ReportResult } from '../types'
import { ErrorBanner } from './ErrorBanner'
import { Spinner } from './Spinner'

interface Props {
  profile: HearingProfile | null
}

export function ClinicalReport({ profile }: Props) {
  const [result, setResult] = useState<ReportResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  async function generate() {
    if (!profile) return
    setLoading(true)
    setError(null)
    setResult(null)
    setCopied(false)
    try {
      setResult(await postReport(profile))
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setLoading(false)
    }
  }

  async function copy() {
    if (!result) return
    await navigator.clipboard.writeText(`${result.report}\n\n${result.disclaimer}`)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="report-section">
      <div className="report-trigger">
        <button className="primary" onClick={generate} disabled={!profile || loading}>
          {loading ? <Spinner label="Generating…" /> : 'Generate Clinical Report'}
        </button>
        {!profile && <span className="hint">Analyze an audiogram first.</span>}
      </div>

      {error && <ErrorBanner message={error} />}

      {result && (
        <div className="report-card">
          <div className="report-header">
            <h4>Clinical report (draft)</h4>
            <button className="ghost report-copy" onClick={copy}>
              {copied ? 'Copied!' : 'Copy'}
            </button>
          </div>
          <div className="report-body">{result.report}</div>
          <p className="report-disclaimer">{result.disclaimer}</p>
        </div>
      )}
    </div>
  )
}
