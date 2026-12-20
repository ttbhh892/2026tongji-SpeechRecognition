import { reactive, ref } from 'vue'
import svm from './svm.json'
import cnn from './cnn.json'

export const samples = { svm, cnn }
export type Model = keyof typeof samples
export type CallTrend = { label: string; score: number; state: string; window_size: number }
type Snapshot = (typeof svm)[number]['result']
export type Result = Omit<Snapshot, 'routing'> & {
  routing: Omit<Snapshot['routing'], 'keyword_hits' | 'keyword_spans'> & {
    keyword_hits: Record<string, string[]>
    keyword_spans: number[][]
  }
  call_id?: string
  segment_id?: number
  end_sec?: number
  trend?: CallTrend
}
export type Point = (typeof svm)[number]['points'][number]
export type Emotion = keyof Point['values']
export const emotions: Emotion[] = ['neutral', 'angry', 'sad', 'fearful']
export const names = { neutral: '中性', angry: '愤怒', sad: '悲伤', fearful: '紧张' }
export const colors = ['#0c9984', '#ef795a', '#6389dc', '#a181d6']
export const percent = (n: number, digits = 1) => (100 * n).toFixed(digits) + '%'
export const clock = (s: number) =>
  [Math.floor(s / 60), Math.floor(s % 60)].map((x) => String(x).padStart(2, '0')).join(':')
export const model = ref<Model>('svm')
export const status = reactive({
  online: false,
  ready: false,
  asr: false,
  stream: false,
  models: { svm: false, cnn: false },
})
export async function request(path: string, body?: FormData) {
  const res = await fetch('/api/' + path, {
    method: body ? 'POST' : 'GET',
    body,
    signal: AbortSignal.timeout(body ? 180000 : 4000),
  })
  const json = await res.json().catch(() => ({}))
  if (!res.ok)
    throw new Error(
      typeof json.detail === 'string'
        ? json.detail
        : '服务请求失败，请检查接口和模型依赖（' + res.status + '）',
    )
  return json
}
export async function refresh() {
  const [health, features] = await Promise.all([
    request('health').catch(() => null),
    request('features').catch(() => null),
  ])
  Object.assign(status, {
    online: health?.status === 'ok',
    models: health?.models || { svm: false, cnn: false },
    stream: !!features?.stream,
    asr: !!features?.asr,
    ready: true,
  })
}
export function reasons(result: Result) {
  return result.routing.reasons.map((line) =>
    line.replace(/angry|fearful|sad|neutral/g, (m) => names[m as Emotion]),
  )
}
export type Entry = {
  id: string
  since: number
  result: Result
  points: Point[]
  source: string
  handled: boolean
}
let serial = 1000
export function entry(result: Result, points: Point[], source: string, age = 0): Entry {
  return { id: 'ER-' + ++serial, since: Date.now() - age * 1000, result, points, source, handled: false }
}
export const queue = ref<Entry[]>(
  [cnn[0], svm[1], cnn[2]].map((c, i) =>
    entry(
      c.result,
      c.points,
      '预设 · ' + c.title + ' · ' + c.result.emotion_model.toUpperCase(),
      [64, 45, 152][i],
    ),
  ),
)
export function toast(message: string) {
  notice.value = message
  clearTimeout(timer)
  timer = window.setTimeout(() => (notice.value = ''), 3200)
}
let timer: number
export const notice = ref('')

export async function rescore(result: Result, points: Point[], waitSeconds = 0) {
  const response = await fetch('/api/route', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal: AbortSignal.timeout(8000),
    body: JSON.stringify({
      emotion_model: result.emotion_model,
      emotion: result.emotion_prediction.emotion,
      confidence: result.emotion_prediction.confidence,
      transcript: result.transcript,
      history: points.slice(-5).map((point) => point.values),
      wait_seconds: waitSeconds,
    }),
  })
  if (!response.ok) throw Error('风险评分更新失败')
  return (await response.json()) as { routing: Result['routing']; trend: CallTrend }
}

export function breakdown(result: Result) {
  const { emotion, semantic, trend, waiting } = result.routing.contributions
  const points = (n: number) => (100 * n).toFixed(1)
  return `情绪 ${points(emotion)} · 语义 ${points(semantic)} · 趋势 ${points(trend)} · 等待 ${points(waiting)}`
}
