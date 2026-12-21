import { reactive, ref } from 'vue'
import zh_svm from './zh_svm.json'
import svm from './svm.json'
import cnn from './cnn.json'

export const samples = { zh_svm, svm, cnn }
export type Model = keyof typeof samples
const modelNames: Record<Model, string> = { zh_svm: '中文 SVM', svm: '英文 SVM', cnn: '英文 CNN' }
export function modelName(id: string) {
  return modelNames[id as Model] ?? id
}
const unavailable = { zh_svm: false, svm: false, cnn: false }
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
export const model = ref<Model>('zh_svm')
export const status = reactive({
  online: false,
  connectedBefore: false,
  ready: false,
  asr: false,
  stream: false,
  models: { ...unavailable },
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
    connectedBefore: status.connectedBefore || health?.status === 'ok',
    models: { ...unavailable, ...health?.models },
    stream: !!features?.stream,
    asr: !!features?.asr,
    ready: true,
  })
}
export function reasons(result: Pick<Result, 'routing'>) {
  return result.routing.reasons.map((line) =>
    line.replace(/angry|fearful|sad|neutral/g, (m) => names[m as Emotion]),
  )
}
export type Entry = {
  id: string
  since: number
  agent?: string
  result: Pick<Result, 'routing' | 'transcript' | 'emotion_model'> & {
    emotion_prediction: Pick<Result['emotion_prediction'], 'confidence' | 'emotion_zh' | 'emotion'>
  }
  points: Point[]
  source: string
  handled?: boolean
}
let serial = 1000
export function entry(result: Result, points: Point[], source: string, age = 0): Entry {
  return { id: 'ER-' + ++serial, since: Date.now() - age * 1000, result, points, source, handled: false }
}
export const demoQueue = ref<Entry[]>(
  [cnn[0], svm[1], cnn[2]].map((c, i) =>
    entry(
      c.result,
      c.points,
      '预设 · ' + c.title + ' · ' + modelName(c.result.emotion_model),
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

export function breakdown(result: Pick<Result, 'routing'>) {
  const { emotion, semantic, trend, waiting } = result.routing.contributions
  const points = (n: number) => (100 * n).toFixed(1)
  return `情绪 ${points(emotion)} · 语义 ${points(semantic)} · 趋势 ${points(trend)} · 等待 ${points(waiting)}`
}


export const offlineDemo = () => status.ready && !status.connectedBefore
export type QueueSnapshot = { waiting: Entry[]; serving: Entry[]; revision: number }
export const agent = sessionStorage.getItem('emoroute-agent') ?? 'A-' + crypto.randomUUID().slice(0, 8)
sessionStorage.setItem('emoroute-agent', agent)

export async function queueRequest<T>(path = '', method = 'GET', body?: object): Promise<T> {
  const response = await fetch('/api/queue' + path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(8000),
  })
  const data = await response.json()
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : '队列请求失败')
  return data
}
