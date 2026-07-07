// Consistent card wrapper for each section: icon tile, layer number, title,
// description. Wraps children in an ErrorBoundary so one section failing never
// breaks the others.

import type { ReactNode } from 'react'
import { ErrorBoundary } from './ErrorBoundary'

interface Props {
  index: number
  title: string
  subtitle: string
  icon: ReactNode
  children: ReactNode
}

export function SectionCard({ index, title, subtitle, icon, children }: Props) {
  return (
    <section className="card">
      <header className="card-header">
        <span className="card-icon">{icon}</span>
        <div className="card-heading">
          <p className="card-step">Layer {index}</p>
          <h2>{title}</h2>
          <p className="card-subtitle">{subtitle}</p>
        </div>
      </header>
      <ErrorBoundary section={title}>{children}</ErrorBoundary>
    </section>
  )
}
