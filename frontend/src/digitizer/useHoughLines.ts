/**
 * Detección de grilla del audiograma por conteo de píxeles de borde.
 *
 * Estrategia: las líneas de la grilla son SÓLO horizontales y verticales,
 * por lo que basta contar píxeles de borde por fila (→ líneas H) y por
 * columna (→ líneas V), sin necesidad de Hough acumulador completo.
 *
 * Pipeline:
 *   1. Escala de grises (0.299R + 0.587G + 0.114B)
 *   2. Magnitud de gradiente por píxel: |gx| + |gy| (diferencias forward)
 *   3. Contar píxeles de borde por fila y columna con umbral EDGE_THRESHOLD
 *   4. Filas con cobertura > H_COVERAGE_THRESHOLD → líneas H candidatas
 *      Columnas con cobertura > V_COVERAGE_THRESHOLD → líneas V candidatas
 *   5. Clusterizar posiciones cercanas (gap ≤ 1.5 % de la dimensión)
 *   6. Extremos = bordes del marco (plotX0/X1/Y0/Y1), sin offsets
 *   7. Líneas internas H → niveles dB (posición relativa, múltiplos de 10)
 *      Líneas internas V → columnas de frecuencia (log, STANDARD_FREQUENCIES)
 *
 * Retorna la misma interfaz GridInfo que useGridDetector.ts para ser
 * un drop-in replacement.
 */

import type { GridInfo } from './useGridDetector'

const STANDARD_FREQUENCIES = [125, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]

const EDGE_THRESHOLD       = 30    // magnitud mínima para considerar píxel de borde (0–510)
const H_COVERAGE_THRESHOLD = 0.50  // fracción del ANCHO para que una fila sea línea H
const V_COVERAGE_THRESHOLD = 0.35  // fracción del ALTO para que una col sea línea V
                                   // (más permisivo: los símbolos interrumpen columnas)
const CLUSTER_RATIO        = 0.015 // gap de clustering = 1.5 % de la dimensión

// ── Debug (solo DEV) ──────────────────────────────────────────────────────────
// Enlace vivo: DigitizerCanvas lo lee para overlay de diagnóstico.
export let __DEBUG_lastGrid: GridInfo | null = null

// ── Utilidades ────────────────────────────────────────────────────────────────

function toGray(imageData: ImageData): Float32Array {
  const { data, width, height } = imageData
  const gray = new Float32Array(width * height)
  for (let i = 0; i < width * height; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]
  }
  return gray
}

/**
 * Suma |gx| + |gy| usando diferencias forward.
 * Produce valores en [0, 510]; un umbral de 30 detecta transiciones
 * blanco↔gris claro y superiores, ignorando ruido de cuantización.
 */
function gradientMag(gray: Float32Array, w: number, h: number): Float32Array {
  const grad = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x
      const gx = x < w - 1 ? Math.abs(gray[idx + 1] - gray[idx]) : 0
      const gy = y < h - 1 ? Math.abs(gray[idx + w] - gray[idx]) : 0
      grad[idx] = gx + gy
    }
  }
  return grad
}

function cluster(positions: number[], gap: number): number[] {
  if (positions.length === 0) return []
  const sorted = [...new Set(positions)].sort((a, b) => a - b)
  const groups: number[][] = [[sorted[0]]]
  for (let i = 1; i < sorted.length; i++) {
    const cur = groups[groups.length - 1]
    if (sorted[i] - cur[cur.length - 1] <= gap) {
      cur.push(sorted[i])
    } else {
      groups.push([sorted[i]])
    }
  }
  return groups.map(g => Math.round(g.reduce((s, v) => s + v, 0) / g.length))
}

function selectEvenly(lines: number[], n: number): number[] {
  if (lines.length <= n) return [...lines]
  const lo = lines[0]
  const hi = lines[lines.length - 1]
  let available: Array<[number, number]> = lines.map((v, i) => [i, v])
  const result: number[] = []
  for (let step = 0; step < n; step++) {
    const target = lo + step * (hi - lo) / Math.max(n - 1, 1)
    const best   = available.reduce((a, b) =>
      Math.abs(b[1] - target) < Math.abs(a[1] - target) ? b : a,
    )
    result.push(best[1])
    available = available.filter(([idx]) => idx !== best[0])
  }
  return result.sort((a, b) => a - b)
}

// ── Detección principal ───────────────────────────────────────────────────────

/**
 * Detecta la grilla del audiograma contando píxeles de borde por fila/columna.
 * Retorna GridInfo o null si no se detecta un marco válido.
 */
export function detectGridHough(imageData: ImageData): GridInfo | null {
  const { width: w, height: h } = imageData
  console.log('[Hough] imageData:', w, 'x', h)

  const gray = toGray(imageData)
  const grad = gradientMag(gray, w, h)

  // Contar píxeles de borde por fila (→ líneas H) y por columna (→ líneas V)
  const rowEdge = new Float32Array(h)
  const colEdge = new Float32Array(w)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (grad[y * w + x] > EDGE_THRESHOLD) {
        rowEdge[y]++
        colEdge[x]++
      }
    }
  }

  // Log top-8 coberturas para calibrar umbrales
  const topH = Array.from(rowEdge, (v, i) => ({ y: i, pct: +(v / w * 100).toFixed(1) }))
    .sort((a, b) => b.pct - a.pct).slice(0, 8)
  const topV = Array.from(colEdge, (v, i) => ({ x: i, pct: +(v / h * 100).toFixed(1) }))
    .sort((a, b) => b.pct - a.pct).slice(0, 8)
  console.log('[Hough] top8 cobertura H (umbral', H_COVERAGE_THRESHOLD * 100 + '%):', topH.map(r => `y${r.y}:${r.pct}%`).join(' '))
  console.log('[Hough] top8 cobertura V (umbral', V_COVERAGE_THRESHOLD * 100 + '%):', topV.map(r => `x${r.x}:${r.pct}%`).join(' '))

  // PASO 1: candidatos usando umbrales separados para H y V,
  // descartando los 2 píxeles en cada borde absoluto de la imagen.
  // El gradiente en y=0/1 y y=h-1/h-2 casi siempre es artefacto
  // del recorte de imagen, no una línea real del audiograma.
  const BORDER_PX = 1  // descarta y ≤ 1 y y ≥ h-2 (y x ≤ 1, x ≥ w-2)

  const hCand: number[] = []
  const vCand: number[] = []
  const borderH: number[] = []
  const borderV: number[] = []

  for (let y = 0; y < h; y++) {
    if (rowEdge[y] > w * H_COVERAGE_THRESHOLD) {
      if (y <= BORDER_PX || y >= h - 1 - BORDER_PX) borderH.push(y)
      else hCand.push(y)
    }
  }
  for (let x = 0; x < w; x++) {
    if (colEdge[x] > h * V_COVERAGE_THRESHOLD) {
      if (x <= BORDER_PX || x >= w - 1 - BORDER_PX) borderV.push(x)
      else vCand.push(x)
    }
  }

  if (borderH.length > 0 || borderV.length > 0) {
    console.log('[Hough] descartadas', borderH.length + borderV.length,
      'líneas en bordes absolutos — H:', borderH, '  V:', borderV)
  }
  console.log('[Hough] candidatos H:', hCand.length, '  V:', vCand.length)

  if (hCand.length < 2 || vCand.length < 2) {
    console.log('[Hough] null — pocos candidatos (necesita ≥2 en cada eje)')
    return null
  }

  // Clusterizar posiciones cercanas
  const gapY = Math.max(3, Math.round(h * CLUSTER_RATIO))
  const gapX = Math.max(3, Math.round(w * CLUSTER_RATIO))
  const hLines = cluster(hCand, gapY)
  const vLines = cluster(vCand, gapX)
  console.log('[Hough] tras cluster — H:', hLines, '  V:', vLines)

  if (hLines.length < 2 || vLines.length < 2) {
    console.log('[Hough] null — pocas líneas tras cluster')
    return null
  }

  // Marco: extremos de los clusters (PASO 2+3: sanity check de bordes)
  // Si el clustering aún colapsó una línea de borde en los primeros/últimos píxeles,
  // avanzar al siguiente candidato para no usar coordenadas de borde de imagen.
  const FRAME_BORDER_SANITY = 2

  let plotX0 = vLines[0]
  let plotX1 = vLines[vLines.length - 1]
  let plotY0 = hLines[0]
  let plotY1 = hLines[hLines.length - 1]

  if (plotY0 <= FRAME_BORDER_SANITY && hLines.length > 2) {
    const next = hLines.find(y => y > FRAME_BORDER_SANITY)
    if (next !== undefined) {
      console.log('[Hough] plotY0 pegado al borde superior, corrigiendo:', plotY0, '→', next)
      plotY0 = next
    }
  }
  if (plotY1 >= h - 1 - FRAME_BORDER_SANITY && hLines.length > 2) {
    const prev = [...hLines].reverse().find(y => y < h - 1 - FRAME_BORDER_SANITY)
    if (prev !== undefined) {
      console.log('[Hough] plotY1 pegado al borde inferior, corrigiendo:', plotY1, '→', prev)
      plotY1 = prev
    }
  }
  if (plotX0 <= FRAME_BORDER_SANITY && vLines.length > 2) {
    const next = vLines.find(x => x > FRAME_BORDER_SANITY)
    if (next !== undefined) {
      console.log('[Hough] plotX0 pegado al borde izquierdo, corrigiendo:', plotX0, '→', next)
      plotX0 = next
    }
  }
  if (plotX1 >= w - 1 - FRAME_BORDER_SANITY && vLines.length > 2) {
    const prev = [...vLines].reverse().find(x => x < w - 1 - FRAME_BORDER_SANITY)
    if (prev !== undefined) {
      console.log('[Hough] plotX1 pegado al borde derecho, corrigiendo:', plotX1, '→', prev)
      plotX1 = prev
    }
  }

  // El marco debe cubrir al menos el 40 % de la imagen en cada eje
  if (plotX1 - plotX0 < w * 0.40 || plotY1 - plotY0 < h * 0.40) {
    console.log('[Hough] null — marco demasiado pequeño:', plotX1 - plotX0, 'x', plotY1 - plotY0)
    return null
  }
  console.log('[Hough] marco:', { plotX0, plotX1, plotY0, plotY1 })

  // Líneas internas (excluir los propios bordes del marco)
  const marginX = Math.max(Math.round((plotX1 - plotX0) * 0.03), gapX)
  const marginY = Math.max(Math.round((plotY1 - plotY0) * 0.03), gapY)
  const internalH = hLines.filter(y => y > plotY0 + marginY && y < plotY1 - marginY)
  const internalV = vLines.filter(x => x > plotX0 + marginX && x < plotX1 - marginX)
  console.log('[Hough] internas H:', internalH.length, '  V:', internalV.length)

  // Eje Y: dB por posición relativa en el marco (-10 dB → 120 dB = 130 dB total)
  // PASO 2: redondear a múltiplos de 10 — cada línea de grilla = 10 dB (no 20)
  const rawY  = internalH
  const rawDb = rawY.map(y => {
    const relPos = (y - plotY0) / (plotY1 - plotY0)
    return Math.round((-10 + relPos * 130) / 10) * 10
  })

  // PASO 1+3: log de espaciados y consistencia con el rango esperado
  const spacingsPx: number[] = []
  for (let i = 1; i < rawY.length; i++) spacingsPx.push(rawY[i] - rawY[i - 1])
  const sortedSp    = [...spacingsPx].sort((a, b) => a - b)
  const medianSpPx  = sortedSp.length > 0 ? sortedSp[Math.floor(sortedSp.length / 2)] : 0
  // -10 → 120 dB = 130 dB = 13 intervalos de 10 dB
  const expectedSpPx = (plotY1 - plotY0) / 13
  console.log('[Hough] espaciado entre H:', spacingsPx.map(Math.round), 'mediana:', Math.round(medianSpPx), 'px')
  console.log('[Hough] esperado por 10dB:', Math.round(expectedSpPx), 'px  ratio mediana/esperado:', rawY.length > 1 ? (medianSpPx / expectedSpPx).toFixed(2) : 'N/A')

  // PASO 1: rellenar gaps — si dos dbLevels consecutivos difieren en > 10 dB
  // existe al menos una línea de grilla que no fue detectada → interpolar su posición
  const filledY:  number[] = rawY.length  > 0 ? [rawY[0]]  : []
  const filledDb: number[] = rawDb.length > 0 ? [rawDb[0]] : []
  for (let i = 1; i < rawY.length; i++) {
    const dbGap = rawDb[i] - rawDb[i - 1]
    if (dbGap > 10) {
      const missingCount = (dbGap / 10) - 1
      console.log(`[Hough] gap ${rawDb[i-1]}→${rawDb[i]} dB: interpolando ${missingCount} línea(s)`)
      for (let k = 1; k <= missingCount; k++) {
        const t = k / (missingCount + 1)
        filledY.push( Math.round(rawY[i - 1]  + t * (rawY[i]  - rawY[i - 1])))
        filledDb.push(rawDb[i - 1] + k * 10)
      }
    }
    filledY.push( rawY[i])
    filledDb.push(rawDb[i])
  }

  // Re-ordenar por posición Y por si las inserciones rompieron el orden
  const combined = filledY.map((y, i) => ({ y, db: filledDb[i] }))
    .sort((a, b) => a.y - b.y)
  const yPixels  = combined.map(c => c.y)
  const dbLevels = combined.map(c => c.db)

  if (yPixels.length !== rawY.length) {
    console.log('[Hough] dbLevels tras relleno:', dbLevels, '(antes:', rawDb, ')')
  }

  const avgSpacing = yPixels.length > 1
    ? (yPixels[yPixels.length - 1] - yPixels[0]) / (yPixels.length - 1)
    : 0
  console.log('[Hough] espaciado H final:', Math.round(avgSpacing), 'px  dbLevels:', dbLevels)

  // Eje X: frecuencias log entre plotX0 (125 Hz) y plotX1 (8000 Hz)
  const nFreq    = Math.min(internalV.length, STANDARD_FREQUENCIES.length)
  const xPixels  = internalV.length >= 2 ? selectEvenly(internalV, nFreq) : [plotX0, plotX1]
  const freqRange = internalV.length >= 2
    ? STANDARD_FREQUENCIES.slice(0, nFreq)
    : [STANDARD_FREQUENCIES[0], STANDARD_FREQUENCIES[STANDARD_FREQUENCIES.length - 1]]

  const result: GridInfo = {
    xPixels, yPixels,
    frequencies: freqRange, dbLevels,
    plotX0, plotX1, plotY0, plotY1,
  }
  console.log('[Hough] éxito:', { plotX0, plotY0, plotX1, plotY1, nH: yPixels.length, nV: xPixels.length })

  // Guardar para overlay de debug en DigitizerCanvas (enlace vivo ES module)
  if (import.meta.env.DEV) __DEBUG_lastGrid = result

  return result
}
