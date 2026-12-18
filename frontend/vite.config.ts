import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Ports and URLs come from the .env file in the repository root (see .env.example).
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, '..', ''), ...process.env }
  return {
    plugins: [react()],
    server: {
      host: env.FRONTEND_HOST || '127.0.0.1',
      port: Number(env.FRONTEND_PORT || 5173),
      proxy: { '/api': env.BACKEND_URL || 'http://127.0.0.1:8000' },
    },
  }
})
