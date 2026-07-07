// Small text helpers shared by the keyword section.

/** Lowercase + strip diacritics, matching the backend's accent-insensitive rule. */
export function normalize(text: string): string {
  return text.normalize('NFKD').replace(/\p{Diacritic}/gu, '').toLowerCase()
}

const WORD_RE = /[\p{L}\p{M}\d]+/gu

/** Build a set of normalized word tokens from the keyword queries. */
export function keywordTokenSet(keywords: string[]): Set<string> {
  const tokens = new Set<string>()
  for (const keyword of keywords) {
    for (const match of keyword.matchAll(WORD_RE)) {
      tokens.add(normalize(match[0]))
    }
  }
  return tokens
}

export interface TextPart {
  text: string
  mark: boolean
}

/** Split text into parts, flagging whole words whose normalized form is a keyword. */
export function highlightParts(text: string, tokens: Set<string>): TextPart[] {
  const parts: TextPart[] = []
  let last = 0
  for (const match of text.matchAll(WORD_RE)) {
    const start = match.index
    if (start > last) parts.push({ text: text.slice(last, start), mark: false })
    const word = match[0]
    parts.push({ text: word, mark: tokens.has(normalize(word)) })
    last = start + word.length
  }
  if (last < text.length) parts.push({ text: text.slice(last), mark: false })
  return parts
}

/** Format seconds as m:ss.s for compact timestamps. */
export function formatTime(seconds: number): string {
  const minutes = Math.floor(seconds / 60)
  const rest = (seconds - minutes * 60).toFixed(1)
  return `${minutes}:${rest.padStart(4, '0')}`
}
