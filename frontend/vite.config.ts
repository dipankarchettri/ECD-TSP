import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const apiPort = process.env.EVRP_API_PORT || '8701'
  return {
    plugins: [react()],
    server: {
      host: '0.0.0.0',
      port: Number(process.env.EVRP_UI_PORT || 8072),
      proxy: {
        '/api': {
          target: `http://127.0.0.1:${apiPort}`,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
        },
        '/live': {
          target: `http://127.0.0.1:${apiPort}`,
          changeOrigin: true,
          ws: true,
        },
      },
    },
  }
})
