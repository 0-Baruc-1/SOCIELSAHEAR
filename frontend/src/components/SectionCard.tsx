// Consistent card wrapper for each section. Wraps children in an ErrorBoundary
// so one section failing never breaks the others.

import type { ReactNode } from 'react'
import { ErrorBoundary } from './ErrorBoundary'

interface Props {
  index: number
  title: string
  subtitle: string
  children: ReactNode
}

export function SectionCard({ index, title, subtitle, children }: Props) {
  return (
    <section className="card">
      <header className="card-header">
        <span className="card-index">{index}</span>
        <div>
          <h2>{title}</h2>
          <p className="card-subtitle">{subtitle}</p>
        </div>
      </header>
      <ErrorBoundary section={title}>{children}</ErrorBoundary>
    </section>
  )
}
