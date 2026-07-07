// App shell: composes the three independent sections and shows backend status.
// Shared state is minimal: the audiogram loaded in Section 1 is passed to
// Section 2 for optional personalized enhancement.

import { useEffect, useState } from 'react'
import './App.css'
import { getHealth } from './api/client'
import type { AudiogramRequest } from './types'
import { SectionCard } from './components/SectionCard'
import { AudiogramSection } from './components/AudiogramSection'
import { EnhanceSection } from './components/EnhanceSection'
import { KeywordSection } from './components/KeywordSection'

export default function App() {
  const [audiogram, setAudiogram] = useState<AudiogramRequest | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)

  useEffect(() => {
    let active = true
    const check = async () => {
      const ok = await getHealth()
      if (active) setOnline(ok)
    }
    check()
    const timer = setInterval(check, 5000)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [])

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>SOCIELSA Hear</h1>
          <p className="tagline">
            Personalized hearing assistance — audiogram compensation, voice enhancement,
            and keyword spotting. An assistant for the clinic; the audiologist validates.
          </p>
        </div>
        <span className={`status ${online === false ? 'status-off' : online ? 'status-on' : ''}`}>
          {online === null ? 'Checking backend…' : online ? 'Backend online' : 'Backend offline'}
        </span>
      </header>

      {online === false && (
        <div className="error-banner" role="alert">
          ⚠ Backend not reachable at localhost:8000. Start it with{' '}
          <code>python -m uvicorn backend.main:app --port 8000</code>. Sections still render;
          each will report its own error when used.
        </div>
      )}

      <main className="sections">
        <SectionCard
          index={1}
          title="Audiogram"
          subtitle="Load an audiogram and see the derived hearing profile (threshold + gain per band)."
        >
          <AudiogramSection onAudiogramChange={setAudiogram} />
        </SectionCard>

        <SectionCard
          index={2}
          title="Voice enhancement"
          subtitle="Upload audio and compare before/after. Optionally personalize by the audiogram above."
        >
          <EnhanceSection audiogram={audiogram} />
        </SectionCard>

        <SectionCard
          index={3}
          title="Keywords & transcription"
          subtitle="Define keywords in text; get a highlighted transcript and timestamped detections."
        >
          <KeywordSection />
        </SectionCard>
      </main>

      <footer className="app-footer">
        SOCIELSA Hear · assistance only, never autonomous diagnosis.
      </footer>
    </div>
  )
}
