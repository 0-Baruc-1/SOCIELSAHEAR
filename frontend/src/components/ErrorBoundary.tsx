// Isolates a section: a render crash in one section shows a local fallback
// instead of taking down the whole app.

import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  section: string
  children: ReactNode
}

interface State {
  error: Error | null
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`Section "${this.props.section}" crashed:`, error, info)
  }

  render() {
    if (this.state.error) {
      return (
        <div className="section-error">
          <strong>This section hit an unexpected error.</strong>
          <p>{this.state.error.message}</p>
          <button onClick={() => this.setState({ error: null })}>Try again</button>
        </div>
      )
    }
    return this.props.children
  }
}
