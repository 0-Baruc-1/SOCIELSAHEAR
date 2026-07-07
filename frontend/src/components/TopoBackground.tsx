// Decorative brand signature: faint topographic contour lines, like the level
// curves around a volcano's peak (a nod to SOCIELSA's LatAm context). Drawn on
// a canvas so the lines stay crisp and cheap; static (no animation) so it never
// distracts from the content. Purely decorative -> aria-hidden.

import { useEffect, useRef } from 'react'

export function TopoBackground() {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    const parent = canvas?.parentElement
    const ctx = canvas?.getContext('2d')
    if (!canvas || !parent || !ctx) return

    function draw() {
      const width = parent!.clientWidth
      const height = parent!.clientHeight
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      canvas!.width = width * dpr
      canvas!.height = height * dpr
      canvas!.style.width = `${width}px`
      canvas!.style.height = `${height}px`
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx!.clearRect(0, 0, width, height)

      // The "peak" sits off to the upper right, so contours crowd there and
      // thin out toward the (text-heavy) left side.
      const peakX = width * 0.84
      const peakY = height * 0.32
      const rings = 26
      const baseRadius = 18
      const ringStep = 24
      const segments = 240

      ctx!.lineWidth = 1
      for (let i = 0; i < rings; i++) {
        const radius = baseRadius + i * ringStep
        ctx!.beginPath()
        for (let s = 0; s <= segments; s++) {
          const angle = (s / segments) * Math.PI * 2
          // Sum of a few sines -> organic, non-circular contours that vary per ring.
          const wobble =
            Math.sin(angle * 3 + i * 0.5) * 6 +
            Math.sin(angle * 5 - i * 0.35) * 4 +
            Math.sin(angle * 2 + i) * 9
          const r = radius + wobble * (0.5 + i * 0.03)
          const x = peakX + Math.cos(angle) * r
          const y = peakY + Math.sin(angle) * r * 0.88 // slight vertical squash
          if (s === 0) ctx!.moveTo(x, y)
          else ctx!.lineTo(x, y)
        }
        ctx!.closePath()
        // Brighter near the peak, fading outward; kept very faint overall.
        const alpha = 0.11 * (1 - i / rings) + 0.02
        ctx!.strokeStyle = `rgba(63, 208, 201, ${alpha})`
        ctx!.stroke()
      }
    }

    draw()
    // Redraw on size changes (responsive + web-font swap changing header height).
    const observer = new ResizeObserver(() => draw())
    observer.observe(parent)
    return () => observer.disconnect()
  }, [])

  return <canvas ref={ref} className="topo" aria-hidden="true" />
}
