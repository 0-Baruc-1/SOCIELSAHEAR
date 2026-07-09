import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'
import fs from 'fs'

// --- onnxruntime-web WASM integration (vendored from the audiogram digitizer) ---
// The digitizer runs ONNX models in the browser (WASM). These helpers serve the
// WASM backend files from the web root in dev and build.
const ORT_FILES_ALLOWLIST = new Set([
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.jsep.mjs',
])

// Vite v8 appends ?import to /public .mjs requests and then blocks them, but ORT
// loads ort-wasm*.mjs via dynamic import(). Strip ?import in dev so they serve as
// static assets (all ORT needs). apply:'serve' → dev only.
function ortWasmDevFix() {
  return {
    name: 'ort-wasm-dev-fix',
    apply: 'serve' as const,
    configureServer(server: any) {
      server.middlewares.use((req: any, _: any, next: () => void) => {
        if (req.url?.match(/^\/ort-wasm.*\.mjs\?import/)) {
          req.url = req.url.replace('?import', '')
        }
        next()
      })
    },
  }
}

// Copy the allowlisted WASM files from node_modules to public/ (dev + build).
function copyOnnxWasm() {
  function doCopy() {
    const src = path.resolve('node_modules/onnxruntime-web/dist')
    const dst = path.resolve('public')
    if (!fs.existsSync(src)) return
    for (const file of fs.readdirSync(src)) {
      if (!ORT_FILES_ALLOWLIST.has(file)) continue
      const target = path.join(dst, file)
      if (!fs.existsSync(target)) {
        fs.copyFileSync(path.join(src, file), target)
        console.log(`[copy-onnx-wasm] copied ${file} -> public/`)
      }
    }
  }
  return { name: 'copy-onnx-wasm', buildStart: doCopy, configureServer: doCopy }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), ortWasmDevFix(), copyOnnxWasm()],

  // Use the "extern wasm" build of onnxruntime-web so Vite does not bundle the
  // WASM into the JS; the files are served from public/ (copied above).
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm'],
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  assetsInclude: ['**/*.onnx'],

  // Isolated Stage-1 test page alongside the main app (temporary).
  build: {
    rollupOptions: {
      input: {
        main: 'index.html',
        digitizer: 'digitizer-test.html',
      },
    },
  },
})
