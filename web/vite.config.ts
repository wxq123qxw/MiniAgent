import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 前端与后端同源：后端（uvicorn 8765）直接托管 web/dist；
// 开发模式下 vite 把 /api 代理到后端。
export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8765' },
  },
  build: { outDir: 'dist', emptyOutDir: true },
})
