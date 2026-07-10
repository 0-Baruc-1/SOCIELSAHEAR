// Shared types mirroring the SOCIELSA Hear backend API responses.

export interface AudiogramRequest {
  patient_id: string
  description: string
  frequencies_hz: number[]
  right_ear_db: number[]
  left_ear_db: number[]
}

export interface BandProfile {
  frequency_hz: number
  threshold_db: number
  gain_db: number
  severity: string
}

export interface EarProfile {
  ear: string
  bands: BandProfile[]
}

export interface HearingProfile {
  patient_id: string
  right: EarProfile
  left: EarProfile
}

export interface TranscriptSegment {
  start: number
  end: number
  text: string
}

export interface Transcript {
  language: string
  text: string
  segments: TranscriptSegment[]
}

export interface KeywordDetection {
  keyword: string
  matched_text: string
  start: number
  end: number
  confidence: number | null
}

export interface KeywordsResult {
  transcript: Transcript
  detections: KeywordDetection[]
}

export interface ReportResult {
  report: string
  disclaimer: string
}
