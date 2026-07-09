import { useCallback, useRef, useState } from 'react'
// Build wasm-only: no JSEP/WebGPU dynamic imports que causan errores en Vercel.
import * as ort from 'onnxruntime-web/wasm'

// Archivos WASM servidos desde root (copiados a public/ por el plugin Vite).
ort.env.wasm.wasmPaths = window.location.origin + '/'
// numThreads=1 evita el requisito de SharedArrayBuffer (crossOriginIsolated).
// Si crossOriginIsolated=false el backend aún funciona en modo single-thread.
ort.env.wasm.numThreads = 1
// Forzar SIMD (disponible en todos los browsers modernos).
ort.env.wasm.simd = true

// Cache de sesiones compartida entre todas las instancias del hook.
const SESSION_CACHE = new Map<string, ort.InferenceSession>()
const LOADING_PROMISES = new Map<string, Promise<ort.InferenceSession>>()

async function getOrCreateSession(modelPath: string): Promise<ort.InferenceSession> {
  const cached = SESSION_CACHE.get(modelPath)
  if (cached) return cached

  let promise = LOADING_PROMISES.get(modelPath)
  if (!promise) {
    promise = ort.InferenceSession.create(modelPath, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      executionMode: 'sequential',
    }).then(session => {
      SESSION_CACHE.set(modelPath, session)
      LOADING_PROMISES.delete(modelPath)
      return session
    })
    LOADING_PROMISES.set(modelPath, promise)
  }
  return promise
}

// ── Hook ──────────────────────────────────────────────────────────────────────

interface UseOnnxModelReturn {
  runModel: (modelPath: string, data: Float32Array) => Promise<Float32Array>
  isLoading: boolean
  error: string | null
  clearError: () => void
}

export function useOnnxModel(): UseOnnxModelReturn {
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const runningRef = useRef(false)

  const runModel = useCallback(async (
    modelPath: string,
    data: Float32Array,
  ): Promise<Float32Array> => {
    if (runningRef.current) throw new Error('Inferencia en curso, espera un momento.')
    runningRef.current = true
    setIsLoading(true)
    setError(null)

    try {
      const session = await getOrCreateSession(modelPath)
      const inputName = session.inputNames[0]
      const tensor = new ort.Tensor('float32', data, [1, 3, 640, 640])
      const outputs = await session.run({ [inputName]: tensor })
      const outputName = session.outputNames[0]
      return outputs[outputName].data as Float32Array
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setError(msg)
      throw err
    } finally {
      runningRef.current = false
      setIsLoading(false)
    }
  }, [])

  const clearError = useCallback(() => setError(null), [])

  return { runModel, isLoading, error, clearError }
}
