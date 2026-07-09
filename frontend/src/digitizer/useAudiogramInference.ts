import { useCallback, useState } from 'react'
import { useOnnxModel } from './useOnnxModel'
import { detectGrid, pixelToFreqDb, type GridInfo } from './useGridDetector'
import { detectGridHough } from './useHoughLines'

// ── Selección de detector de grilla ──────────────────────────────────────────

function detectGridWithFallback(imageData: ImageData): GridInfo | null {
  const hough = detectGridHough(imageData)
  if (hough) {
    console.log('[Grid] detector: Hough (JS puro)')
    return hough
  }
  console.log('[Grid] Hough fallido → detector de densidad')
  return detectGrid(imageData)
}

// ── Clases por modelo ─────────────────────────────────────────────────────────

export const CLASSES_OD = [
  'circle_right', 'triangle_right', 'bone_right',
  'bracket_right', 'arrow_down', 'ldl_ucl', 'tbmright',
]
export const CLASSES_OI = [
  'cross_left', 'square_left', 'bone_left',
  'bracket_left', 'arrow_down', 'ldl_ucl', 'tbmleft',
]
export const CLASSES_FULL = [
  'circle_right', 'cross_left', 'triangle_right',
  'square_left', 'bone_right', 'bone_left',
  'bracket_right', 'bracket_left', 'arrow_down',
  'ldl_ucl', 'tbmright', 'tbmleft',
]

const OD_CLASSES = new Set(['circle_right', 'triangle_right', 'bone_right', 'bracket_right', 'tbmright'])
const OI_CLASSES = new Set(['cross_left', 'square_left', 'bone_left', 'bracket_left', 'tbmleft'])
const FREQ_BINS = [125, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]

// ── Tipos ─────────────────────────────────────────────────────────────────────

export interface Detection {
  class_name: string
  confidence: number
  bbox: [number, number, number, number]  // x1, y1, x2, y2 — coordenadas originales
}

export type DetectionSide = 'OD' | 'OI' | 'bilateral'

export interface AudiogramDetection extends Detection {
  freq: number            // Hz, redondeado al bin más cercano
  db: number              // dB HL, redondeado a múltiplos de 5
  side: DetectionSide
}

export interface ImageResult {
  file: File
  detections: AudiogramDetection[]
  origW: number
  origH: number
}

export interface AnalysisResult {
  mode: 'full' | 'separate'
  fullImage?: ImageResult
  odImage?: ImageResult
  oiImage?: ImageResult
  allDetections: AudiogramDetection[]
}

// ── Preprocesamiento ──────────────────────────────────────────────────────────

interface PadInfo {
  scale: number
  padLeft: number
  padTop: number
  origW: number
  origH: number
}

async function preprocess(file: File): Promise<{
  data: Float32Array
  padInfo: PadInfo
  origImageData: ImageData
}> {
  const bitmap = await createImageBitmap(file)
  const origW = bitmap.width
  const origH = bitmap.height

  // Capturar ImageData a resolución original para la detección de grilla.
  // Se hace ANTES del resize a 640×640 para preservar la densidad de píxeles.
  const origCanvas = document.createElement('canvas')
  origCanvas.width  = origW
  origCanvas.height = origH
  const origCtx = origCanvas.getContext('2d')!
  origCtx.drawImage(bitmap, 0, 0)
  const origImageData = origCtx.getImageData(0, 0, origW, origH)

  // Letterbox resize a 640×640 para la entrada del modelo ONNX
  const scale   = Math.min(640 / origW, 640 / origH)
  const newW    = Math.round(origW * scale)
  const newH    = Math.round(origH * scale)
  const padLeft = Math.floor((640 - newW) / 2)
  const padTop  = Math.floor((640 - newH) / 2)

  const canvas = document.createElement('canvas')
  canvas.width  = 640
  canvas.height = 640
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = '#000000'
  ctx.fillRect(0, 0, 640, 640)
  ctx.drawImage(bitmap, padLeft, padTop, newW, newH)
  bitmap.close()

  const { data } = ctx.getImageData(0, 0, 640, 640)
  const tensor = new Float32Array(3 * 640 * 640)
  for (let i = 0; i < 640 * 640; i++) {
    const s = i * 4
    tensor[0 * 640 * 640 + i] = data[s]     / 255
    tensor[1 * 640 * 640 + i] = data[s + 1] / 255
    tensor[2 * 640 * 640 + i] = data[s + 2] / 255
  }

  return { data: tensor, padInfo: { scale, padLeft, padTop, origW, origH }, origImageData }
}

// ── Postprocesamiento ─────────────────────────────────────────────────────────

function iou(
  a: { x1: number; y1: number; x2: number; y2: number },
  b: { x1: number; y1: number; x2: number; y2: number },
): number {
  const ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1)
  const ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2)
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
  if (inter === 0) return 0
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)
}

function nms<T extends { x1: number; y1: number; x2: number; y2: number; confidence: number }>(
  dets: T[],
  threshold: number,
): T[] {
  const order = [...dets].sort((a, b) => b.confidence - a.confidence)
  const keep: T[] = []
  const suppressed = new Set<T>()
  for (const a of order) {
    if (suppressed.has(a)) continue
    keep.push(a)
    for (const b of order) {
      if (b === a || suppressed.has(b)) continue
      if (iou(a, b) > threshold) suppressed.add(b)
    }
  }
  return keep
}

function postprocess(
  output: Float32Array,
  classNames: string[],
  padInfo: PadInfo,
  confThreshold = 0.25,
  iouThreshold = 0.45,
): Detection[] {
  const nc = classNames.length
  const ROWS = 8400
  const result: Detection[] = []

  for (let ci = 0; ci < nc; ci++) {
    // Acumular detecciones de esta clase
    type RawBox = { x1: number; y1: number; x2: number; y2: number; confidence: number }
    const classDets: RawBox[] = []

    for (let r = 0; r < ROWS; r++) {
      const cx = output[0 * ROWS + r]
      const cy = output[1 * ROWS + r]
      const w  = output[2 * ROWS + r]
      const h  = output[3 * ROWS + r]
      const score = output[(4 + ci) * ROWS + r]
      if (score < confThreshold) continue

      // cx,cy,w,h ya están en espacio 640×640 (píxeles absolutos, no 0-1)
      classDets.push({
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
        confidence: score,
      })
    }

    for (const box of nms(classDets, iouThreshold)) {
      // Deshacer el letterbox padding para obtener coordenadas originales
      const x1 = Math.max(0, (box.x1 - padInfo.padLeft) / padInfo.scale)
      const y1 = Math.max(0, (box.y1 - padInfo.padTop)  / padInfo.scale)
      const x2 = Math.min(padInfo.origW, (box.x2 - padInfo.padLeft) / padInfo.scale)
      const y2 = Math.min(padInfo.origH, (box.y2 - padInfo.padTop)  / padInfo.scale)

      result.push({
        class_name: classNames[ci],
        confidence: box.confidence,
        bbox: [x1, y1, x2, y2],
      })
    }
  }

  return result
}

// ── Enriquecimiento ───────────────────────────────────────────────────────────


function xToFreq(cxPlot: number): number {
  const raw = 125 * Math.pow(2, cxPlot * Math.log2(8000 / 125))
  return FREQ_BINS.reduce((prev, curr) =>
    Math.abs(Math.log2(curr / raw)) < Math.abs(Math.log2(prev / raw)) ? curr : prev,
  )
}

function yToDb(cyPlot: number): number {
  return Math.round(Math.max(-10, Math.min(120, -10 + cyPlot * 130)) / 5) * 5
}

function classToSide(cls: string, fallback: DetectionSide = 'bilateral'): DetectionSide {
  if (OD_CLASSES.has(cls)) return 'OD'
  if (OI_CLASSES.has(cls)) return 'OI'
  return fallback
}

function enrich(
  dets: Detection[],
  origW: number,
  origH: number,
  grid: GridInfo | null,
  fallbackSide: DetectionSide = 'bilateral',
): AudiogramDetection[] {
  return dets.map(d => {
    const cx = (d.bbox[0] + d.bbox[2]) / 2
    const cy = (d.bbox[1] + d.bbox[3]) / 2

    let freq: number
    let db: number

    if (grid) {
      // Interpolación directa sobre líneas detectadas (más preciso)
      const mapped = pixelToFreqDb(cx, cy, grid)
      freq = mapped.freq
      db   = mapped.db
    } else {
      // Fallback calibrado para paneles cortados (~287×269 px).
      // Usa límites en píxeles absolutos calculados desde el tamaño real
      // de la imagen, no fracciones fijas que dependen del tamaño.
      const plotX0 = Math.round(origW * 0.18)  // ~52 px en 287 px de ancho
      const plotX1 = Math.round(origW * 0.97)  // ~278 px
      const plotY0 = Math.round(origH * 0.08)  // ~22 px en 269 px de alto
      const plotY1 = Math.round(origH * 0.88)  // ~237 px
      const cx_plot = Math.max(0, Math.min(1, (cx - plotX0) / (plotX1 - plotX0)))
      const cy_plot = Math.max(0, Math.min(1, (cy - plotY0) / (plotY1 - plotY0)))
      freq = xToFreq(cx_plot)
      db   = yToDb(cy_plot)
    }

    const _px0 = grid ? grid.plotX0 : Math.round(origW * 0.18)
    const _px1 = grid ? grid.plotX1 : Math.round(origW * 0.97)
    const _py0 = grid ? grid.plotY0 : Math.round(origH * 0.08)
    const _py1 = grid ? grid.plotY1 : Math.round(origH * 0.88)
    const cx_plot = +Math.max(0, Math.min(1, (cx - _px0) / (_px1 - _px0))).toFixed(3)
    const cy_plot = +Math.max(0, Math.min(1, (cy - _py0) / (_py1 - _py0))).toFixed(3)
    console.log('[Enrich]', {
      class: d.class_name,
      cx_px: Math.round(cx), cy_px: Math.round(cy),
      plotX0: _px0, plotX1: _px1,
      plotY0: _py0, plotY1: _py1,
      cx_plot, cy_plot,
      freq, db,
    })

    if (grid) {
      const cx_norm = (cx - grid.plotX0) / (grid.plotX1 - grid.plotX0)
      const freqRaw = 125 * Math.pow(2, cx_norm * Math.log2(8000 / 125))
      console.log('[Freq]', d.class_name,
        'cx_px:', Math.round(cx),
        'plotX0:', grid.plotX0, 'plotX1:', grid.plotX1,
        'cx_norm:', cx_norm.toFixed(3),
        'freqRaw:', Math.round(freqRaw), '→ snap:', freq,
        'dB:', db,
      )
    } else {
      console.log('[Freq]', d.class_name, 'cx_px:', Math.round(cx), '→ freq:', freq, 'dB:', db, '(no grid)')
    }

    return { ...d, freq, db, side: classToSide(d.class_name, fallbackSide) }
  })
}

// Deduplicación post-NMS: agrupa por (clase, freq, dB) y conserva
// la detección de mayor confianza. Elimina duplicados que sobreviven
// al NMS porque tienen IoU bajo pero mapean al mismo punto audiométrico.
function deduplicate(dets: AudiogramDetection[]): AudiogramDetection[] {
  const best = new Map<string, AudiogramDetection>()
  for (const d of dets) {
    const key = `${d.class_name}|${d.freq}|${d.db}`
    const prev = best.get(key)
    if (!prev || d.confidence > prev.confidence) best.set(key, d)
  }
  return [...best.values()]
}

// ── Hook ──────────────────────────────────────────────────────────────────────

interface InferenceFiles {
  full?: File
  od?: File
  oi?: File
}

export function useAudiogramInference() {
  const { runModel } = useOnnxModel()
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const analyze = useCallback(async (
    mode: 'full' | 'separate',
    files: InferenceFiles,
  ): Promise<AnalysisResult> => {
    setIsAnalyzing(true)
    setError(null)

    try {
      if (mode === 'full' && files.full) {
        const { data, padInfo, origImageData } = await preprocess(files.full)
        const grid = detectGridWithFallback(origImageData)
        const output = await runModel('/models/model_full_int8.onnx', data)
        const dets = postprocess(output, CLASSES_FULL, padInfo)
        console.log('[Detections raw]', dets.map(d => ({
          class: d.class_name,
          cx: Math.round((d.bbox[0] + d.bbox[2]) / 2),
          cy: Math.round((d.bbox[1] + d.bbox[3]) / 2),
          w:  Math.round(d.bbox[2] - d.bbox[0]),
          h:  Math.round(d.bbox[3] - d.bbox[1]),
          score: +d.confidence.toFixed(3),
        })))
        const enriched = deduplicate(enrich(dets, padInfo.origW, padInfo.origH, grid))
        return {
          mode: 'full',
          fullImage: { file: files.full, detections: enriched, origW: padInfo.origW, origH: padInfo.origH },
          allDetections: enriched,
        }
      }

      if (mode === 'separate') {
        const all: AudiogramDetection[] = []
        let odImage: ImageResult | undefined
        let oiImage: ImageResult | undefined

        if (files.od) {
          const { data, padInfo, origImageData } = await preprocess(files.od)
          const grid = detectGridWithFallback(origImageData)
          const output = await runModel('/models/model_od_int8.onnx', data)
          const dets = postprocess(output, CLASSES_OD, padInfo)
          console.log('[Detections raw]', dets.map(d => ({
          class: d.class_name,
          cx: Math.round((d.bbox[0] + d.bbox[2]) / 2),
          cy: Math.round((d.bbox[1] + d.bbox[3]) / 2),
          w:  Math.round(d.bbox[2] - d.bbox[0]),
          h:  Math.round(d.bbox[3] - d.bbox[1]),
          score: +d.confidence.toFixed(3),
        })))
        const enriched = deduplicate(enrich(dets, padInfo.origW, padInfo.origH, grid, 'OD'))
          odImage = { file: files.od, detections: enriched, origW: padInfo.origW, origH: padInfo.origH }
          all.push(...enriched)
        }

        if (files.oi) {
          const { data, padInfo, origImageData } = await preprocess(files.oi)
          const grid = detectGridWithFallback(origImageData)
          const output = await runModel('/models/model_oi_int8.onnx', data)
          const dets = postprocess(output, CLASSES_OI, padInfo)
          console.log('[Detections raw]', dets.map(d => ({
          class: d.class_name,
          cx: Math.round((d.bbox[0] + d.bbox[2]) / 2),
          cy: Math.round((d.bbox[1] + d.bbox[3]) / 2),
          w:  Math.round(d.bbox[2] - d.bbox[0]),
          h:  Math.round(d.bbox[3] - d.bbox[1]),
          score: +d.confidence.toFixed(3),
        })))
        const enriched = deduplicate(enrich(dets, padInfo.origW, padInfo.origH, grid, 'OI'))
          oiImage = { file: files.oi, detections: enriched, origW: padInfo.origW, origH: padInfo.origH }
          all.push(...enriched)
        }

        return { mode: 'separate', odImage, oiImage, allDetections: all }
      }

      throw new Error('Modo de análisis inválido o archivos no disponibles.')
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
      throw err
    } finally {
      setIsAnalyzing(false)
    }
  }, [runModel])

  return { analyze, isAnalyzing, error }
}
