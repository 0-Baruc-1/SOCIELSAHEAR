// Clinical-style audiogram for one ear. Plain SVG, no chart library.
//
// Conventions an audiologist expects:
//   - X: frequency in Hz, octave (log) spacing, low pitch -> high pitch.
//   - Y: hearing level in dB HL, 0 at the TOP, worse hearing lower down.
//   - Faint severity zones (normal -> profound) shaded behind the curves.
//   - Threshold curve (the loss) + derived gain curve, clearly differentiated.
//   - Threshold markers colored by per-band severity, explained in the legend.

import type { EarProfile } from '../types'

export interface SeverityLevel {
  key: string
  label: string
  color: string
  min: number
  max: number
}

// Semantic good -> bad ramp, kept distinct from the aqua/coral series colors.
export const SEVERITY_LEVELS: SeverityLevel[] = [
  { key: 'normal', label: 'Normal', color: '#4ade80', min: -10, max: 25 },
  { key: 'mild', label: 'Mild', color: '#a3e635', min: 25, max: 40 },
  { key: 'moderate', label: 'Moderate', color: '#fbbf24', min: 40, max: 70 },
  { key: 'severe', label: 'Severe', color: '#fb923c', min: 70, max: 90 },
  { key: 'profound', label: 'Profound', color: '#f87171', min: 90, max: 120 },
]

const SEVERITY_COLOR: Record<string, string> = Object.fromEntries(
  SEVERITY_LEVELS.map((s) => [s.key, s.color]),
)

const THRESHOLD_COLOR = '#3fd0c9' // aqua
const GAIN_COLOR = '#ff7a66' // coral

const W = 400
const H = 300
const L = 54
const R = 20
const T = 20
const B = 54
const PLOT_W = W - L - R
const PLOT_H = H - T - B
const DB_MIN = -10
const DB_MAX = 120

function xFor(index: number, count: number): number {
  if (count === 1) return L + PLOT_W / 2
  return L + (index / (count - 1)) * PLOT_W
}

function yFor(db: number): number {
  const clamped = Math.min(Math.max(db, DB_MIN), DB_MAX)
  return T + ((clamped - DB_MIN) / (DB_MAX - DB_MIN)) * PLOT_H
}

interface Props {
  profile: EarProfile
}

export function AudiogramChart({ profile }: Props) {
  const bands = profile.bands
  const count = bands.length

  const thresholdPath = bands.map((b, i) => `${xFor(i, count)},${yFor(b.threshold_db)}`).join(' ')
  const gainPath = bands.map((b, i) => `${xFor(i, count)},${yFor(b.gain_db)}`).join(' ')

  const majorDb = [0, 20, 40, 60, 80, 100, 120]
  const minorDb = [10, 30, 50, 70, 90, 110]

  return (
    <div className="chart">
      <h4 className="chart-title">{profile.ear === 'right' ? 'Right ear' : 'Left ear'}</h4>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${profile.ear} ear audiogram`}>
        {/* Severity zones (very faint) */}
        {SEVERITY_LEVELS.map((s) => {
          const y1 = yFor(s.min)
          const y2 = yFor(s.max)
          return (
            <rect
              key={s.key}
              x={L}
              y={y1}
              width={PLOT_W}
              height={y2 - y1}
              fill={s.color}
              opacity={0.05}
            />
          )
        })}

        {/* Minor + major horizontal grid, with dB labels */}
        {minorDb.map((db) => (
          <line key={`m${db}`} className="grid-minor" x1={L} x2={W - R} y1={yFor(db)} y2={yFor(db)} />
        ))}
        {majorDb.map((db) => (
          <g key={`M${db}`}>
            <line className="grid-major" x1={L} x2={W - R} y1={yFor(db)} y2={yFor(db)} />
            <text className="axis-label" x={L - 8} y={yFor(db) + 3} textAnchor="end">
              {db}
            </text>
          </g>
        ))}

        {/* Vertical grid + frequency labels */}
        {bands.map((b, i) => (
          <g key={b.frequency_hz}>
            <line className="grid-major" x1={xFor(i, count)} x2={xFor(i, count)} y1={T} y2={T + PLOT_H} />
            <text className="axis-label" x={xFor(i, count)} y={H - B + 18} textAnchor="middle">
              {b.frequency_hz >= 1000 ? `${b.frequency_hz / 1000}k` : b.frequency_hz}
            </text>
          </g>
        ))}

        {/* Axis titles */}
        <text className="axis-title" x={L + PLOT_W / 2} y={H - 8} textAnchor="middle">
          Frequency (Hz)
        </text>
        <text
          className="axis-title"
          x={16}
          y={T + PLOT_H / 2}
          textAnchor="middle"
          transform={`rotate(-90 16 ${T + PLOT_H / 2})`}
        >
          Hearing level (dB HL)
        </text>

        {/* Gain curve (dashed coral) with square markers */}
        <polyline className="line-gain" points={gainPath} fill="none" />
        {bands.map((b, i) => (
          <rect
            key={`g${b.frequency_hz}`}
            x={xFor(i, count) - 3}
            y={yFor(b.gain_db) - 3}
            width={6}
            height={6}
            fill={GAIN_COLOR}
          />
        ))}

        {/* Threshold curve (solid aqua) with severity-colored circle markers */}
        <polyline className="line-threshold" points={thresholdPath} fill="none" />
        {bands.map((b, i) => (
          <circle
            key={`t${b.frequency_hz}`}
            cx={xFor(i, count)}
            cy={yFor(b.threshold_db)}
            r={4.5}
            fill={SEVERITY_COLOR[b.severity] ?? '#888'}
            stroke="#12222d"
            strokeWidth={1.5}
          >
            <title>
              {b.frequency_hz} Hz — {b.threshold_db} dB HL ({b.severity}); gain {b.gain_db} dB
            </title>
          </circle>
        ))}
      </svg>
    </div>
  )
}

/** Shared legend rendered once below both ear charts. */
export function ChartLegend() {
  return (
    <div className="chart-legend">
      <div className="legend-series">
        <span className="legend-item">
          <svg width="26" height="10" aria-hidden="true">
            <line x1="1" y1="5" x2="25" y2="5" stroke={THRESHOLD_COLOR} strokeWidth="2.5" />
            <circle cx="13" cy="5" r="3.5" fill={THRESHOLD_COLOR} />
          </svg>
          Threshold
        </span>
        <span className="legend-item">
          <svg width="26" height="10" aria-hidden="true">
            <line
              x1="1"
              y1="5"
              x2="25"
              y2="5"
              stroke={GAIN_COLOR}
              strokeWidth="2.5"
              strokeDasharray="5 3"
            />
          </svg>
          Derived gain
        </span>
      </div>
      <div className="legend-sep" />
      <div className="legend-severity">
        {SEVERITY_LEVELS.map((s) => (
          <span key={s.key} className="legend-item">
            <span className="sev-dot" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  )
}
