// STAGE 1 — isolated test screen for the vendored audiogram digitizer.
// Upload an audiogram image, run the ONNX pipeline in the browser, and show the
// raw detections. NOT wired to Section 1 or the backend — verification only.

import { useState, type CSSProperties } from 'react'
import { useAudiogramInference, type AnalysisResult } from './useAudiogramInference'

export function DigitizerTest() {
  const { analyze, isAnalyzing, error } = useAudiogramInference()
  const [mode, setMode] = useState<'full' | 'separate'>('separate')
  const [full, setFull] = useState<File | null>(null)
  const [od, setOd] = useState<File | null>(null)
  const [oi, setOi] = useState<File | null>(null)
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [runError, setRunError] = useState<string | null>(null)

  const canRun = mode === 'full' ? !!full : !!od || !!oi

  async function run() {
    setRunError(null)
    setResult(null)
    try {
      const files = mode === 'full' ? { full: full ?? undefined } : { od: od ?? undefined, oi: oi ?? undefined }
      setResult(await analyze(mode, files))
    } catch (err) {
      setRunError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <div style={styles.page}>
      <h1 style={styles.h1}>Audiogram Digitizer — isolated test</h1>
      <p style={styles.note}>
        Stage 1 verification only. Runs the ONNX pipeline in the browser and prints the raw
        detections. Not connected to Section 1 or any backend.
      </p>

      <div style={styles.controls}>
        <label style={styles.field}>
          <span>Mode</span>
          <select value={mode} onChange={(e) => setMode(e.target.value as 'full' | 'separate')}>
            <option value="separate">separate (OD + OI)</option>
            <option value="full">full (both ears in one image)</option>
          </select>
        </label>

        {mode === 'full' ? (
          <label style={styles.field}>
            <span>Full audiogram image</span>
            <input type="file" accept="image/*" onChange={(e) => setFull(e.target.files?.[0] ?? null)} />
          </label>
        ) : (
          <>
            <label style={styles.field}>
              <span>Right ear (OD)</span>
              <input type="file" accept="image/*" onChange={(e) => setOd(e.target.files?.[0] ?? null)} />
            </label>
            <label style={styles.field}>
              <span>Left ear (OI)</span>
              <input type="file" accept="image/*" onChange={(e) => setOi(e.target.files?.[0] ?? null)} />
            </label>
          </>
        )}

        <button style={styles.button} onClick={run} disabled={!canRun || isAnalyzing}>
          {isAnalyzing ? 'Analyzing…' : 'Run inference'}
        </button>
      </div>

      {(error || runError) && <p style={styles.error}>Error: {runError ?? error}</p>}

      {result && (
        <div>
          <h2 style={styles.h2}>Detections ({result.allDetections.length})</h2>
          {result.allDetections.length === 0 ? (
            <p style={styles.note}>
              No detections. Confirm the image is a real audiogram photo/scan (the models were
              trained on those). Check the browser console for the pipeline logs.
            </p>
          ) : (
            <table style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>class_name</th>
                  <th style={styles.th}>confidence</th>
                  <th style={styles.th}>freq (Hz)</th>
                  <th style={styles.th}>db (HL)</th>
                  <th style={styles.th}>side</th>
                </tr>
              </thead>
              <tbody>
                {result.allDetections.map((d, i) => (
                  <tr key={i}>
                    <td style={styles.td}>{d.class_name}</td>
                    <td style={styles.td}>{d.confidence.toFixed(3)}</td>
                    <td style={styles.td}>{d.freq}</td>
                    <td style={styles.td}>{d.db}</td>
                    <td style={styles.td}>{d.side}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <details style={{ marginTop: 16 }}>
            <summary>Raw JSON (allDetections)</summary>
            <pre style={styles.pre}>{JSON.stringify(result.allDetections, null, 2)}</pre>
          </details>
        </div>
      )}
    </div>
  )
}

const styles: Record<string, CSSProperties> = {
  page: { maxWidth: 900, margin: '0 auto', padding: 24, fontFamily: 'system-ui, sans-serif' },
  h1: { fontSize: 24, marginBottom: 8 },
  h2: { fontSize: 18, marginTop: 24, marginBottom: 8 },
  note: { color: '#666', fontSize: 14, marginBottom: 16 },
  controls: { display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'flex-end', marginBottom: 16 },
  field: { display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13, fontWeight: 600 },
  button: { padding: '9px 18px', fontWeight: 600, cursor: 'pointer' },
  error: { color: '#c0392b', fontWeight: 600 },
  table: { borderCollapse: 'collapse', width: '100%', fontSize: 14 },
  th: { textAlign: 'left', borderBottom: '2px solid #ccc', padding: '6px 10px' },
  td: { borderBottom: '1px solid #eee', padding: '6px 10px', fontFamily: 'monospace' },
  pre: { background: '#f4f4f4', padding: 12, overflowX: 'auto', fontSize: 12 },
}
