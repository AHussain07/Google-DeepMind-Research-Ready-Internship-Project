import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    open: true,
    // Forward API calls to the FastAPI backend so the browser talks to one
    // origin. This avoids CORS and keeps the backend URL out of the frontend.
    // Use 127.0.0.1 rather than localhost: Node resolves localhost to the
    // IPv6 ::1 first, where uvicorn is not listening, and every request then
    // waits about two seconds before falling back to IPv4.
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
