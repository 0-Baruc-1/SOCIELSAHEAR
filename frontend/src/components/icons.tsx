// Small inline stroke icons (no icon library). 24x24, stroke = currentColor so
// they inherit the accent color from their container.

const base = {
  width: 22,
  height: 22,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.6,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
}

/** Ear — audiogram / hearing (Section 1). */
export function EarIcon() {
  return (
    <svg {...base} aria-hidden="true">
      <path d="M6 9a6 6 0 0 1 12 0c0 2.6-1.9 3.6-3.1 4.4-1 .7-1.6 1.3-1.6 2.7A2.8 2.8 0 0 1 10.5 18.6" />
      <path d="M9 9.3A3 3 0 0 1 15 9.5c0 1.4-1 2.1-1.9 2.7" />
    </svg>
  )
}

/** Waveform — voice enhancement (Section 2). */
export function WaveIcon() {
  return (
    <svg {...base} aria-hidden="true">
      <path d="M4 10.5v3" />
      <path d="M8 7v10" />
      <path d="M12 4v16" />
      <path d="M16 8v8" />
      <path d="M20 10.5v3" />
    </svg>
  )
}

/** Tag — text keywords (Section 3). */
export function TagIcon() {
  return (
    <svg {...base} aria-hidden="true">
      <path d="M3.6 12.6 11 5.2a2 2 0 0 1 1.4-.6H18a2 2 0 0 1 2 2v5.6a2 2 0 0 1-.6 1.4l-7.4 7.4a2 2 0 0 1-2.8 0l-5.6-5.6a2 2 0 0 1 0-2.8Z" />
      <circle cx="15.4" cy="8.6" r="1.3" />
    </svg>
  )
}
