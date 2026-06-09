import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          // Charts are the heaviest dependency — split them out for caching.
          recharts: ['recharts'],
          react: ['react', 'react-dom'],
        },
      },
    },
  },
});
