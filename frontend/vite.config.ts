import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { readFileSync } from 'node:fs'

// Keep individual test records out of the browser bundle.
function reviewRate(model: string) {
  const file = new URL('../results/' + model + '/predictions.csv', import.meta.url)
  const [header, ...rows] = readFileSync(file, 'utf8').trim().split(/\r?\n/)
  const index = header.split(',').indexOf('confidence')
  if (index < 0 || !rows.length) throw Error('Invalid predictions.csv for ' + model)
  return rows.filter((row) => Number(row.split(',')[index]) < 0.4).length / rows.length
}

const proxy = { '/api': { target: 'http://127.0.0.1:8000', ws: true } }
export default defineConfig({
  plugins: [vue()],
  define: {
    __REVIEW__: JSON.stringify({
      zh_svm: reviewRate('emotiontalk_svm'),
      svm: reviewRate('svm'),
      cnn: reviewRate('cnn'),
    }),
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          charts: ['echarts/core', 'echarts/charts', 'echarts/components', 'echarts/renderers'],
        },
      },
    },
  },
  server: { proxy, fs: { allow: ['.', '../results'] } },
  preview: { proxy },
})
