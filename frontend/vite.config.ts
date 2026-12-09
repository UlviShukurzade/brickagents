import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The Python backend serves the API on :8020 (Brick itself uses :8000); in dev, Vite proxies /api to it.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    proxy: { '/api': 'http://127.0.0.1:8020' },
  },
})
