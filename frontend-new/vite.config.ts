import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/evidence': 'http://localhost:8000',
      '/uploads': 'http://localhost:8000',
    },
  },
})