// Simple waveform visualization to make the before/after difference tangible.
// Decodes the audio in the browser (Web Audio API) and draws peak bars on a
// canvas. Purely visual: if decoding fails (e.g. a codec the browser can't
// decode), it renders nothing and the audio player still works.

import { useEffect, useRef } from 'react'

const COLORS = {
  before: '#5f7883', // faint — the noisy original
  after: '#3fd0c9', // aqua — the clean result
}

interface Props {
  url: string
  variant: 'before' | 'after'
}

export function Waveform({ url, variant }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const bufferRef = useRef<AudioBuffer | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    let cancelled = false

    function render() {
      const buffer = bufferRef.current
      if (!canvas || !buffer) return
      const ctx = canvas.getContext('2d')
      if (!ctx) return

      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const width = canvas.clientWidth
      const height = canvas.clientHeight
      canvas.width = width * dpr
      canvas.height = height * dpr
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)

      const data = buffer.getChannelData(0)
      const bars = Math.max(48, Math.floor(width / 3))
      const block = Math.floor(data.length / bars)
      const mid = height / 2
      const barWidth = (width / bars) * 0.62
      ctx.fillStyle = COLORS[variant]

      for (let i = 0; i < bars; i++) {
        let peak = 0
        for (let j = 0; j < block; j++) {
          const v = Math.abs(data[i * block + j] || 0)
          if (v > peak) peak = v
        }
        const barHeight = Math.max(1, peak * height * 0.9)
        const x = i * (width / bars) + (width / bars - barWidth) / 2
        ctx.fillRect(x, mid - barHeight / 2, barWidth, barHeight)
      }
    }

    async function load() {
      try {
        const response = await fetch(url)
        const arrayBuffer = await response.arrayBuffer()
        const audioContext = new AudioContext()
        const buffer = await audioContext.decodeAudioData(arrayBuffer)
        audioContext.close()
        if (cancelled) return
        bufferRef.current = buffer
        render()
      } catch {
        // Unsupported codec or fetch error: leave the canvas empty.
      }
    }

    load()
    const observer = new ResizeObserver(() => render())
    observer.observe(canvas)
    return () => {
      cancelled = true
      observer.disconnect()
    }
  }, [url, variant])

  return <canvas ref={canvasRef} className="waveform" aria-hidden="true" />
}
