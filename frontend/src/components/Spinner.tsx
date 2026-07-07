// Small inline loading indicator with a label (audio calls take a few seconds).

interface Props {
  label?: string
}

export function Spinner({ label = 'Processing…' }: Props) {
  return (
    <span className="spinner">
      <span className="spinner-dot" />
      {label}
    </span>
  )
}
