/**
 * Detección dinámica de la grilla del audiograma a partir de ImageData.
 *
 * Porta la lógica de GridDetector (Python/OpenCV) al browser usando Canvas API.
 * En lugar de Hough transform, usa perfiles de proyección (suma de píxeles oscuros
 * por fila y por columna), que es equivalente para audiogramas bien digitalizados.
 *
 * Pipeline (paralelo al Python):
 *   1. Escala de grises
 *   2. Perfiles horizontal/vertical de densidad de píxeles oscuros
 *   3. Encontrar picos fuertes (> 30 % del máximo del perfil)
 *   4. Clusterizar picos cercanos → una posición por línea  (_cluster)
 *   5. Eliminar líneas en el borde de la imagen  (trim)
 *   6. Seleccionar las N líneas más equiespaciadas  (_select_evenly)
 *   7. Asignar frecuencias / niveles dB estándar
 *   8. Interpolación lineal para mapear píxeles → valores  (_interp)
 */

const STANDARD_FREQUENCIES = [125, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
const STANDARD_DB_LEVELS    = Array.from({ length: 14 }, (_, i) => -10 + i * 10) // -10 … 120


// Umbral de píxel para considerarlo "oscuro" (0 = negro, 255 = blanco).
// 200 captura tanto líneas negras como grises (típico en scans de audiogramas).
const DARK_THRESHOLD = 200

// Mínimo de líneas detectadas (en cada eje) para considerar válida la grilla.
const MIN_LINES = 4

export interface GridInfo {
  xPixels:     number[]   // posiciones X (px) de cada columna de frecuencia
  yPixels:     number[]   // posiciones Y (px) de cada fila de dB
  frequencies: number[]   // valores Hz correspondientes a xPixels
  dbLevels:    number[]   // valores dB correspondientes a yPixels
  // Límites ajustados del área del plot (con offset de marco aplicado)
  plotX0: number
  plotX1: number
  plotY0: number
  plotY1: number
}

// ── Utilidades ────────────────────────────────────────────────────────────────

function maxOf(arr: Float32Array): number {
  let m = 0
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i]
  return m
}

function toGray(imageData: ImageData): Float32Array {
  const { data, width, height } = imageData
  const gray = new Float32Array(width * height)
  for (let i = 0; i < width * height; i++) {
    gray[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]
  }
  return gray
}

/** Cuenta píxeles oscuros por fila (rowProf) y por columna (colProf). */
function buildProfiles(
  gray: Float32Array,
  w: number,
  h: number,
): { rowProf: Float32Array; colProf: Float32Array } {
  const rowProf = new Float32Array(h)
  const colProf = new Float32Array(w)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (gray[y * w + x] < DARK_THRESHOLD) {
        rowProf[y]++
        colProf[x]++
      }
    }
  }
  return { rowProf, colProf }
}

/** Devuelve índices donde el perfil supera el umbral. */
function peakPositions(profile: Float32Array, threshold: number): number[] {
  const out: number[] = []
  for (let i = 0; i < profile.length; i++) {
    if (profile[i] > threshold) out.push(i)
  }
  return out
}

/**
 * Fusiona posiciones dentro de `gap` píxeles en su media.
 * Puerto directo de Python _cluster().
 */
function cluster(positions: number[], gap: number): number[] {
  if (positions.length === 0) return []
  const pts = [...new Set(positions)].sort((a, b) => a - b)
  const groups: number[][] = [[pts[0]]]
  for (let i = 1; i < pts.length; i++) {
    const cur = groups[groups.length - 1]
    if (pts[i] - cur[cur.length - 1] <= gap) {
      cur.push(pts[i])
    } else {
      groups.push([pts[i]])
    }
  }
  return groups.map(g => Math.round(g.reduce((s, v) => s + v, 0) / g.length))
}

/**
 * Selecciona `n` líneas que mejor aproximen un espaciado uniforme lo→hi.
 * Puerto directo de Python _select_evenly().
 */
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

// ── API pública ───────────────────────────────────────────────────────────────

/**
 * Detecta la grilla del audiograma a partir de la ImageData de la imagen original.
 * Devuelve null si no se encuentran suficientes líneas (usa fallback en ese caso).
 */
export function detectGrid(imageData: ImageData): GridInfo | null {
  const { width: w, height: h } = imageData
  console.log('[Grid] imageData:', w, 'x', h)

  const gray = toGray(imageData)
  const { rowProf, colProf } = buildProfiles(gray, w, h)

  const rowMax = maxOf(rowProf)
  const colMax = maxOf(colProf)
  console.log('[Grid] perfil max — filas:', rowMax, '  columnas:', colMax)

  if (rowMax === 0 || colMax === 0) {
    console.log('[Grid] null — imagen en blanco (max=0)')
    return null
  }

  // Candidatos: posiciones con densidad ≥ 15 % del máximo
  // (reducido de 30 % para capturar líneas tenues en paneles pequeños)
  const rawH = peakPositions(rowProf, rowMax * 0.15)
  const rawV = peakPositions(colProf, colMax * 0.15)
  console.log('[Grid] peaks antes de cluster — H:', rawH.length, '  V:', rawV.length)

  if (rawH.length < MIN_LINES || rawV.length < MIN_LINES) {
    console.log('[Grid] null — pocos peaks brutos (H:', rawH.length, ', V:', rawV.length, ', mín:', MIN_LINES, ')')
    return null
  }

  // Clusterizar picos cercanos (gap = 2 % de la dimensión, mínimo 3 px)
  const gapY = Math.max(Math.round(h * 0.02), 3)
  const gapX = Math.max(Math.round(w * 0.02), 3)
  let hLines = cluster(rawH, gapY)
  let vLines = cluster(rawV, gapX)
  console.log('[Grid] tras cluster — H:', hLines, '  V:', vLines)

  // Eliminar líneas pegadas al borde de la imagen (artefactos de marco)
  hLines = hLines.filter(y => y > h * 0.04 && y < h * 0.96)
  vLines = vLines.filter(x => x > w * 0.04 && x < w * 0.96)
  console.log('[Grid] tras trim bordes — H:', hLines.length, '  V:', vLines.length)

  if (hLines.length < 3 || vLines.length < 2) {
    console.log('[Grid] null — pocas líneas tras trim (H:', hLines.length, ', V:', vLines.length, ', mín H:3 V:2)')
    return null
  }

  // Límites del área del plot a partir de las líneas detectadas.
  // Si la última línea cae en zona interior (línea de grilla, no borde del plot),
  // se usa un porcentaje fijo del tamaño de la imagen como borde derecho/inferior.
  let   plotX0 = vLines[0]
  let   plotX1 = vLines[vLines.length - 1]
  let   plotY0 = hLines[0]
  let   plotY1 = hLines[hLines.length - 1]

  // La primera línea vertical detectada suele ser el borde del marco, no el
  // inicio del eje de frecuencias (125 Hz). Saltar ~5 % del ancho para alinearse
  // con la primera columna real de frecuencias.
  plotX0 = Math.round(plotX0 + w * 0.06)

  // Excluir el marco derecho si plotX1 llega hasta el borde de la imagen.
  if (plotX1 >= w * 0.80) {
    plotX1 = Math.round(w * 0.96)
  }
  console.log('[Grid] plotX0 ajustado:', plotX0, 'plotX1 final:', plotX1)

  if (plotX1 < w * 0.80) {
    plotX1 = Math.round(w * 0.97)
    console.log('[Grid] plotX1 ajustado a 97 % del ancho:', plotX1)
  }
  if (plotY1 < h * 0.75) {
    plotY1 = Math.round(h * 0.88)
    console.log('[Grid] plotY1 ajustado a 88 % del alto:', plotY1)
  }
  plotY0 = Math.round(plotY0 - h * 0.05)
  if (plotY0 < 0) plotY0 = 0
  plotY1 = Math.round(plotY1 + h * 0.02)
  if (plotY1 > h) plotY1 = h
  console.log('[Grid] plotY0 ajustado:', plotY0, 'plotY1 ajustado:', plotY1)

  // Seleccionar las N líneas más equiespaciadas
  const nFreq = Math.min(vLines.length, STANDARD_FREQUENCIES.length)
  const nDb   = Math.min(hLines.length, STANDARD_DB_LEVELS.length)

  // Con 2 líneas verticales se detectaron solo los bordes del plot.
  // Mapear directamente al rango completo de frecuencias [125, 8000].
  // Con más líneas, asignar una frecuencia estándar por columna detectada.
  const xPixels   = vLines.length === 2 ? [plotX0, plotX1] : selectEvenly(vLines, nFreq)
  const freqRange = vLines.length === 2
    ? [STANDARD_FREQUENCIES[0], STANDARD_FREQUENCIES[STANDARD_FREQUENCIES.length - 1]]
    : STANDARD_FREQUENCIES.slice(0, nFreq)

  const yPixels = selectEvenly(hLines, nDb)
  const avgSpacing = yPixels.length > 1
    ? (yPixels[yPixels.length - 1] - yPixels[0]) / (yPixels.length - 1)
    : 0
  console.log('[Grid] espaciado promedio líneas H:', Math.round(avgSpacing), 'px')

  const dbLevels = yPixels.map(y => {
    const relPos = (y - plotY0) / (plotY1 - plotY0)
    return Math.round((-10 + relPos * 130) / 20) * 20
  })
  console.log('[Grid] dbLevels por posición relativa:', dbLevels)

  const result: GridInfo = {
    xPixels,
    yPixels,
    frequencies: freqRange,
    dbLevels,
    plotX0, plotX1, plotY0, plotY1,
  }
  console.log('[Grid] éxito:', { plotX0, plotY0, plotX1, plotY1 })
  console.log('[Grid] dbLevels asignados:', result.dbLevels, 'yPixels:', result.yPixels)
  console.log('[Grid] resultado:', result)
  return result
}

/**
 * Mapea un centro de bbox (cx, cy) en píxeles de la imagen original
 * a (freq Hz, dB HL) usando los límites ajustados del plot (plotX0/X1/Y0/Y1).
 * Usa normalización directa en lugar de interpLinear sobre xPixels,
 * para que plotX0 (con offset de marco) sea siempre el ancla izquierda.
 */
export function pixelToFreqDb(
  cx: number,
  cy: number,
  grid: GridInfo,
): { freq: number; db: number } {
  const cx_norm = Math.max(0, Math.min(1, (cx - grid.plotX0) / (grid.plotX1 - grid.plotX0)))
  const cy_norm = Math.max(0, Math.min(1, (cy - grid.plotY0) / (grid.plotY1 - grid.plotY0)))

  const freqRaw = 125 * Math.pow(2, cx_norm * Math.log2(8000 / 125))
  const freq = freqRaw > 0
    ? STANDARD_FREQUENCIES.reduce((a, b) =>
        Math.abs(Math.log2(b / freqRaw)) < Math.abs(Math.log2(a / freqRaw)) ? b : a,
      )
    : STANDARD_FREQUENCIES[0]

  const SNAP_THRESHOLD = 8

  for (let i = 0; i < grid.yPixels.length; i++) {
    if (Math.abs(cy - grid.yPixels[i]) <= SNAP_THRESHOLD) {
      const db = grid.dbLevels[i]
      console.log('[Grid] snap dB:', db, 'cy:', cy, 'línea:', grid.yPixels[i])
      return { freq, db }
    }
  }

  let db: number
  if (grid.yPixels.length >= 2) {
    const last = grid.yPixels.length - 1
    let db_raw: number
    if (cy < grid.yPixels[0]) {
      const dy  = grid.yPixels[1]    - grid.yPixels[0]
      const dDb = grid.dbLevels[1]   - grid.dbLevels[0]
      db_raw = grid.dbLevels[0] + (cy - grid.yPixels[0]) / dy * dDb
    } else if (cy > grid.yPixels[last]) {
      const dy  = grid.yPixels[last] - grid.yPixels[last - 1]
      const dDb = grid.dbLevels[last] - grid.dbLevels[last - 1]
      db_raw = grid.dbLevels[last] + (cy - grid.yPixels[last]) / dy * dDb
    } else {
      let i = 0
      while (i < last - 1 && cy > grid.yPixels[i + 1]) i++
      const y0  = grid.yPixels[i],  y1  = grid.yPixels[i + 1]
      const db0 = grid.dbLevels[i], db1 = grid.dbLevels[i + 1]
      db_raw = db0 + (cy - y0) / (y1 - y0) * (db1 - db0)
    }
    db = Math.round(Math.max(-10, Math.min(120, db_raw)) / 5) * 5
  } else {
    db = Math.round(Math.max(-10, Math.min(120, -10 + cy_norm * 130)) / 5) * 5
  }

  return { freq, db }
}
