// App shell: composes the three independent sections and shows backend status.
// Shared state is minimal: the audiogram loaded in Section 1 is passed to
// Section 2 for optional personalized enhancement.

import { useEffect, useState } from 'react'
import './App.css'
import { getHealth } from './api/client'
import type { AudiogramRequest } from './types'
import { SectionCard } from './components/SectionCard'
import { TopoBackground } from './components/TopoBackground'
import { EarIcon, TagIcon, WaveIcon } from './components/icons'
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
        <TopoBackground />
        <div className="masthead">
          <div className="masthead-top">
            <p className="eyebrow">Clinical hearing assistant</p>
            <span
              className={`status ${online === false ? 'status-off' : online ? 'status-on' : ''}`}
            >
              <span className="status-dot" />
              {online === null ? 'Checking backend…' : online ? 'Backend online' : 'Backend offline'}
            </span>
          </div>
          <h1 className="wordmark">
            SOCIELSA <span className="brand-accent">Hear</span>
          </h1>
          <p className="tagline">
            Personalized hearing assistance — audiogram compensation, voice enhancement,
            and keyword spotting. An assistant for the clinic; the audiologist validates.
          </p>
        </div>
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
          icon={<EarIcon />}
        >
          <AudiogramSection onAudiogramChange={setAudiogram} />
        </SectionCard>

        <SectionCard
          index={2}
          title="Voice enhancement"
          subtitle="Upload audio and compare before/after. Optionally personalize by the audiogram above."
          icon={<WaveIcon />}
        >
          <EnhanceSection audiogram={audiogram} />
        </SectionCard>

        <SectionCard
          index={3}
          title="Keywords & transcription"
          subtitle="Define keywords in text; get a highlighted transcript and timestamped detections."
          icon={<TagIcon />}
        >
          <KeywordSection />
        </SectionCard>
      </main>

      <footer className="app-footer">
        <p className="disclaimer">
          <span className="disclaimer-tag">Clinical safety</span>
          <span>
            SOCIELSA Hear is an <strong>assistant</strong>. It supports the audiologist and
            never makes an <strong>autonomous diagnosis</strong>.
          </span>
        </p>
      </footer>
    </div>
  )
}
