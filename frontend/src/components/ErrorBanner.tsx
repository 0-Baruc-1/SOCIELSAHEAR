// Visible error message for a failed API call within a section.

interface Props {
  message: string
}

export function ErrorBanner({ message }: Props) {
  return (
    <div className="error-banner" role="alert">
      ⚠ {message}
    </div>
  )
}
