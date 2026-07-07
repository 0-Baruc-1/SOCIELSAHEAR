// Simple SVG chart for one ear: hearing threshold and derived gain per frequency.
// No chart library — just plain SVG, kept readable for a demo.
//
// The y-axis is dB, drawn in audiogram convention (0 dB at the top, worse hearing
// lower down). Threshold shows the loss; gain shows the Layer-1 compensation.

import type { EarProfile } from '../types'

const WIDTH = 340
const HEIGHT = 240
const PAD_LEFT = 40
const PAD_RIGHT = 16
const PAD_TOP = 20
const PAD_BOTTOM = 40
const DB_MIN = -10
const DB_MAX = 120

const PLOT_W = WIDTH - PAD_LEFT - PAD_RIGHT
const PLOT_H = HEIGHT - PAD_TOP - PAD_BOTTOM

// Severity → color for the threshold markers.
const SEVERITY_COLOR: Record<string, string> = {
  normal: '#22c55e',
  mild: '#84cc16',
  moderate: '#f59e0b',
  severe: '#ef4444',
  profound: '#b91c1c',
}

function xFor(index: number, count: number): number {
  if (count === 1) return PAD_LEFT + PLOT_W / 2
  return PAD_LEFT + (index / (count - 1)) * PLOT_W
}

function yFor(db: number): number {
  const clamped = Math.min(Math.max(db, DB_MIN), DB_MAX)
  return PAD_TOP + ((clamped - DB_MIN) / (DB_MAX - DB_MIN)) * PLOT_H
}

interface Props {
  profile: EarProfile
}

export function AudiogramChart({ profile }: Props) {
  const bands = profile.bands
  const count = bands.length

  const thresholdPoints = bands.map((b, i) => `${xFor(i, count)},${yFor(b.threshold_db)}`).join(' ')
  const gainPoints = bands.map((b, i) => `${xFor(i, count)},${yFor(b.gain_db)}`).join(' ')

  const dbGrid = [0, 20, 40, 60, 80, 100, 120]

  return (
    <div className="chart">
      <h4 className="chart-title">{profile.ear === 'right' ? 'Right ear' : 'Left ear'}</h4>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={`${profile.ear} ear audiogram`}>
        {/* Horizontal dB grid + labels */}
        {dbGrid.map((db) => (
          <g key={db}>
            <line
              x1={PAD_LEFT}
              x2={WIDTH - PAD_RIGHT}
              y1={yFor(db)}
              y2={yFor(db)}
              className="grid-line"
            />
            <text x={PAD_LEFT - 6} y={yFor(db) + 3} className="axis-label" textAnchor="end">
              {db}
            </text>
          </g>
        ))}

        {/* Frequency labels */}
        {bands.map((b, i) => (
          <text
            key={b.frequency_hz}
            x={xFor(i, count)}
            y={HEIGHT - PAD_BOTTOM + 16}
            className="axis-label"
            textAnchor="middle"
          >
            {b.frequency_hz >= 1000 ? `${b.frequency_hz / 1000}k` : b.frequency_hz}
          </text>
        ))}
        <text
          x={PAD_LEFT + PLOT_W / 2}
          y={HEIGHT - 4}
          className="axis-caption"
          textAnchor="middle"
        >
          Frequency (Hz)
        </text>

        {/* Gain line (derived compensation) */}
        <polyline points={gainPoints} className="line-gain" fill="none" />
        {bands.map((b, i) => (
          <circle key={`g${b.frequency_hz}`} cx={xFor(i, count)} cy={yFor(b.gain_db)} r={3} className="dot-gain" />
        ))}

        {/* Threshold line (hearing loss), markers colored by severity */}
        <polyline points={thresholdPoints} className="line-threshold" fill="none" />
        {bands.map((b, i) => (
          <circle
            key={`t${b.frequency_hz}`}
            cx={xFor(i, count)}
            cy={yFor(b.threshold_db)}
            r={4}
            fill={SEVERITY_COLOR[b.severity] ?? '#666'}
            stroke="#fff"
            strokeWidth={1}
          >
            <title>
              {b.frequency_hz} Hz — threshold {b.threshold_db} dB ({b.severity}), gain {b.gain_db} dB
            </title>
          </circle>
        ))}
      </svg>
      <div className="legend">
        <span className="legend-item">
          <span className="swatch swatch-threshold" /> Threshold (dB HL)
        </span>
        <span className="legend-item">
          <span className="swatch swatch-gain" /> Derived gain (dB)
        </span>
      </div>
    </div>
  )
}
