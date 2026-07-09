// Entry point for the isolated Stage-1 digitizer test page (digitizer-test.html).
// Separate from the main app (src/main.tsx) so it touches nothing else.

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { DigitizerTest } from './digitizer/DigitizerTest'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <DigitizerTest />
  </StrictMode>,
)
