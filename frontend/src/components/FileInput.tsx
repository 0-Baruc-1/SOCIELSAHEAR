// Styled file picker. Wraps a visually-hidden <input type="file"> so the control
// matches the design system (the native picker can't be styled and shows OS-locale
// text). Behavior is unchanged: the same change event still reaches the parent —
// this only tracks the chosen name locally for display.

import { useState, type ChangeEvent } from 'react'

interface Props {
  accept?: string
  onChange: (event: ChangeEvent<HTMLInputElement>) => void
  buttonLabel?: string
}

export function FileInput({ accept, onChange, buttonLabel = 'Choose file' }: Props) {
  const [name, setName] = useState<string | null>(null)

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    setName(event.target.files?.[0]?.name ?? null)
    onChange(event)
  }

  return (
    <label className="file-input">
      <span className="file-input-button">{buttonLabel}</span>
      <span className="file-input-name" title={name ?? undefined}>
        {name ?? 'No file selected'}
      </span>
      <input type="file" accept={accept} onChange={handleChange} />
    </label>
  )
}
