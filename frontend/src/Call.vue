<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount, onDeactivated, watch } from 'vue'
import { onBeforeRouteLeave, useRouter } from 'vue-router'
import {
  Mic,
  Upload,
  Play,
  Pause,
  Square,
  AudioLines,
  MessageSquareText,
  Activity,
  Waypoints,
  ChartNoAxesColumn,
  Copy,
  Headphones,
  ChevronRight,
  PenLine,
  Check,
  RefreshCw,
  FileAudio,
  Volume2,
} from 'lucide-vue-next'
import {
  samples,
  activeModels,
  modelName,
  model,
  status,
  percent,
  clock,
  emotions,
  colors,
  names,
  entry,
  demoQueue,
  offlineDemo,
  queueRequest,
  toast,
  request,
  rescore,
  breakdown,
  reasons,
  type Result,
  type Point,
} from './state'
import { connect, wav, capture, peaks } from './audio'
import Trend from './Trend.vue'
import recordings from './recordings.json'

const router = useRouter()
const player = ref<HTMLAudioElement>()
const picker = ref<HTMLInputElement>()
const preset = ref(0)
const snapshot = ref(false)
const title = ref('')
const result = ref<Result>()
const points = ref<Point[]>([])
const trend = ref<Result['trend']>()
const callId = ref('')
const text = ref('')
const editing = ref(false)
const source = ref('')
const bars = ref<number[]>([])
const position = ref(0)
const duration = ref(0)
const playing = ref(false)
const recording = ref(false)
const busy = ref('')
const error = ref('')
const sent = ref('')
const ticket = ref('')
let submissionId = ''
const speed = ref(1)
const file = ref<File>()
const live = ref(false)
const frozen = computed(() => !!busy.value || recording.value)
const emotion = computed(() => result.value?.emotion_prediction)
const route = computed(() => result.value?.routing)
const terms = computed(() => Object.values(route.value?.keyword_hits ?? {}).flat())
const spans = computed(() => {
  const segment = result.value?.transcript ?? ''
  const full = text.value
  if (!segment || !full.endsWith(segment)) return [full]
  const chars = Array.from(segment)
  const parts = [full.slice(0, full.length - segment.length)]
  let previous = 0
  for (const [start, end] of route.value?.keyword_spans ?? []) {
    parts[parts.length - 1] += chars.slice(previous, start).join('')
    parts.push(chars.slice(start, end).join(''), '')
    previous = end
  }
  parts[parts.length - 1] += chars.slice(previous).join('')
  return parts
})
const progress = computed(() => (duration.value ? position.value / duration.value : 0))
let cleanup: (() => Promise<void>) | undefined
let socket: ReturnType<typeof connect> | undefined
let version = 0
let mono: Float32Array | undefined
const sampling = ref(false)
const corrected = ref(false)

function reset() {
  ticket.value = ''
  submissionId = ''
  trend.value = undefined
  callId.value = ''
  version++
  sampling.value = false
  mono = undefined
  corrected.value = false
  player.value?.pause()
  if (source.value.startsWith('blob:')) URL.revokeObjectURL(source.value)
  source.value = ''
  file.value = undefined
  duration.value = position.value = 0
  error.value = sent.value = text.value = ''
  points.value = []
  bars.value = []
  editing.value = false
  result.value = undefined
  speed.value = 1
  snapshot.value = false
}
async function prepare(audio: File, id: number) {
  if (id !== version) return
  file.value = audio
  source.value = URL.createObjectURL(audio)
  try {
    const context = new OfflineAudioContext(1, 1, 16000)
    const data = await context.decodeAudioData(await audio.arrayBuffer())
    if (id !== version) return
    mono = data.getChannelData(0)
    if (data.numberOfChannels > 1) {
      const mix = new Float32Array(data.length)
      for (let i = 0; i < data.numberOfChannels; i++) {
        const channel = data.getChannelData(i)
        for (let j = 0; j < mix.length; j++) mix[j] += channel[j] / data.numberOfChannels
      }
      mono = mix
    }
    bars.value = peaks(mono)
    duration.value = data.duration
  } catch {
    if (id === version) toast('浏览器不支持此格式的预览，可直接提交后端分析')
  }
}
async function example(i: number) {
  reset()
  const id = version
  preset.value = i
  const recording = recordings[i - samples.zh_svm.length]
  if (recording) {
    title.value = recording.title
    text.value = recording.transcript
    try {
      const name = 'recording-' + recording.id + '.wav'
      const response = await fetch('/cases/' + name)
      if (!response.ok) throw Error()
      await prepare(new File([await response.blob()], name, { type: 'audio/wav' }), id)
      if (id !== version) return
      if (status.online && status.models[model.value]) await analyze()
      else error.value = '录音已加载，连接模型服务后请点击重新分析。'
    } catch {
      if (id === version) error.value = '录音加载失败，请重新选择案例'
    }
    return
  }
  snapshot.value = model.value !== 'zh_cnn'
  const item = samples[model.value === 'zh_cnn' ? 'zh_svm' : model.value][i]
  title.value = item.title
  result.value = model.value === 'zh_cnn' ? undefined : item.result
  points.value = model.value === 'zh_cnn' ? [] : item.points
  text.value = item.result.transcript
  try {
    const res = await fetch('/cases/' + i + '.wav')
    if (!res.ok) throw Error()
    await prepare(new File([await res.blob()], i + '.wav', { type: 'audio/wav' }), id)
    if (id === version && model.value === 'zh_cnn') {
      if (status.online && status.models.zh_cnn) await analyze()
      else error.value = '中文 CNN 尚无预设结果。训练完成并启动后端后，请点击重新分析。'
    }
  } catch {
    if (id === version) error.value = '案例音频加载失败，请重新选择案例'
  }
}
onMounted(() => example(0))
watch(model, () => {
  trend.value = undefined
  callId.value = ''
  // Comparing models must not overwrite an existing ticket or its history.
  ticket.value = ''
  submissionId = ''
  if (preset.value >= 0 && !corrected.value) example(preset.value)
  else {
    version++
    sampling.value = false
    result.value = undefined
    points.value = []
    sent.value = ''
    error.value = ''
  }
})
onBeforeRouteLeave(() => {
  if (recording.value) {
    toast('请先结束录音')
    return false
  }
})
onDeactivated(() => player.value?.pause())
onBeforeUnmount(() => {
  socket?.close()
  cleanup?.()
  reset()
})

function seek(e: MouseEvent) {
  const box = (e.currentTarget as HTMLElement).getBoundingClientRect()
  if (player.value && duration.value && !recording.value)
    player.value.currentTime = (duration.value * (e.clientX - box.left)) / box.width
}
async function play() {
  if (!player.value) return
  if (playing.value) player.value.pause()
  else
    try {
      await player.value.play()
    } catch {
      toast('当前音频无法播放，请检查格式')
    }
}
function changeSpeed() {
  speed.value = speed.value === 2 ? 0.75 : speed.value + 0.25
  if (player.value) player.value.playbackRate = speed.value
}
async function upload() {
  const input = picker.value!
  const value = input.files?.[0]
  input.value = ''
  if (!value) return
  if (!/\.(wav|flac|ogg|aiff?)$/i.test(value.name) || !value.size || value.size > 25 * 1024 * 1024) {
    error.value = '请上传 25 MB 以内的非空 WAV、FLAC、OGG、AIFF 或 AIF 文件'
    return
  }
  reset()
  preset.value = -1
  title.value = value.name
  busy.value = '读取音频'
  await prepare(value, version)
  busy.value = ''
  if (status.online) await analyze(true)
  else error.value = '后端离线，已加载音频。启动服务后可重新分析。'
}
// Bound extra inference for long uploads. A window is at most four seconds.
async function sampleTrend(data: Float32Array, id: number) {
  const count = Math.min(8, Math.floor(data.length / 32000))
  if (count < 2) return
  sampling.value = true
  const sampled: Point[] = []
  let key = ''
  try {
    key = (await request('calls?model=' + model.value, new FormData())).call_id
    if (id !== version) return
    callId.value = key
    for (let i = 1; i <= count; i++) {
      const end = Math.floor((data.length * i) / count)
      const start = Math.max(Math.floor((data.length * (i - 1)) / count), end - 64000)
      const form = new FormData()
      form.append('audio', wav(data.subarray(start, end)))
      form.append('call_id', key)
      form.append('segment_id', String(i))
      form.append('end_sec', String(end / 16000))
      form.append('emotion_model', model.value)
      const response = (await request('analyze', form)) as Result
      if (version !== id) return
      sampled.push({ time: end / 16000, values: response.emotion_prediction.probabilities })
      if (i >= 2) {
        points.value = [...sampled]
        trend.value = response.trend
        callId.value = key
      }
    }
  } catch {
    if (version === id) toast('分段分析中断，继续整段分析')
  } finally {
    if (key) await request('calls/' + key + '/end', new FormData()).catch(() => null)
    if (version === id) sampling.value = false
  }
}
async function analyze(auto = false) {
  if (!file.value || frozen.value) return
  error.value = ''
  editing.value = false
  sent.value = ''
  snapshot.value = false
  const form = new FormData()
  form.append('audio', file.value)
  form.append('emotion_model', model.value)
  result.value = undefined
  try {
    if (auto && status.asr && !text.value.trim()) {
      busy.value = '正在转写'
      try {
        text.value = (await request('transcribe', form)).transcript
      } catch {
        error.value = '自动转写失败，已保留现有文本。可手动编辑后再分析。'
      }
    }
    busy.value = '正在分析'
    form.append('transcript', text.value)
    if (!points.value.length && mono && !sampling.value) await sampleTrend(mono, version)
    const summary = submissionId || callId.value
    if (summary) form.append('summary_id', summary)
    const response = (await request('analyze', form)) as Result
    if (response.emotion_model !== model.value)
      throw Error('服务返回的模型与当前选择不一致，请确认后端版本')
    callId.value = response.call_id ?? callId.value
    if (!response.routing || !response.emotion_prediction) throw Error('分析接口响应不完整')
    result.value = response
    if (points.value.length <= 1)
      points.value = [
        {
          time: response.emotion_prediction.duration_sec,
          values: response.emotion_prediction.probabilities,
        },
      ]
    if (points.value.length >= 3) {
      try {
        const updated = await rescore(response, points.value)
        result.value = { ...response, ...updated }
        trend.value = updated.trend
      } catch {
        error.value = '趋势评分更新失败，当前仅显示整段分析结果'
      }
    }
    toast('整段通话分析完成')
  } catch (e) {
    error.value = e instanceof Error ? '分析失败，' + e.message : '分析失败，请检查后端服务'
  } finally {
    busy.value = ''
  }
}

const capacity = 16000 * 600
let buffer: Float32Array
let length = 0
function block(pcm: Float32Array) {
  const size = Math.min(pcm.length, capacity - length)
  if (!size) return
  buffer.set(pcm.subarray(0, size), length)
  length += size
  position.value = length / 16000
  bars.value = peaks(buffer.subarray(Math.max(0, length - 64000), length))
  if (length % 64000 === 0) socket?.send(buffer.slice(length - 64000, length))
  if (length === capacity) void stop()
}
async function start() {
  player.value?.pause()
  busy.value = '请求麦克风'
  try {
    cleanup = await capture(block, () => void stop())
    reset()
    preset.value = -1
    title.value = '麦克风录音'
    buffer = new Float32Array(capacity)
    length = 0
    recording.value = true
    live.value = status.stream
    if (live.value)
      socket = connect(
        model.value,
        status.asr,
        (r) => {
          const time = r.end_sec ?? (points.value.length + 1) * 4
          trend.value = r.trend
          callId.value = r.call_id ?? ''
          points.value.push({ time, values: r.emotion_prediction.probabilities })
          text.value += r.transcript
          result.value = r
        },
        () => {
          live.value = false
          toast('实时通道中断，录音结束后可做整段分析')
        },
      )
  } catch {
    error.value = '无法开启麦克风，请检查设备、站点权限并使用 localhost 或 HTTPS'
  } finally {
    busy.value = ''
  }
}
async function stop() {
  if (!cleanup || busy.value) return
  busy.value = '保存录音'
  await cleanup()
  cleanup = undefined
  if (live.value && length % 64000 >= 3200)
    socket?.send(buffer.slice(length - (length % 64000), length))
  const complete = await socket?.finish()
  if (!live.value || !complete) {
    points.value = []
    trend.value = undefined
    callId.value = ''
  }
  socket = undefined
  recording.value = false
  position.value = 0
  busy.value = ''
  if (length < 3200) {
    error.value = '录音不足 0.2 秒，请重新录制'
    return
  }
  const data = buffer.slice(0, length)
  mono = data
  buffer = new Float32Array()
  file.value = wav(data)
  source.value = URL.createObjectURL(file.value)
  bars.value = peaks(data)
  duration.value = length / 16000
  if (status.online) await analyze(true)
  else error.value = '后端离线，录音已保留在当前页面，可连接后重试。'
}
async function enqueue() {
  if (sent.value) {
    router.push('/queue')
    return
  }
  if (!result.value || frozen.value) return
  const source = (preset.value >= 0 ? '预设 · ' : '') + title.value
  if (offlineDemo()) {
    const row = entry(result.value, points.value, source)
    demoQueue.value.push(row)
    sent.value = row.id
    toast('仅加入本页离线演示队列')
    return
  }
  const r = result.value
  submissionId ||= callId.value || crypto.randomUUID()
  busy.value = '同步队列'
  try {
    const row = await queueRequest<{ id: string }>(
      ticket.value ? '/' + ticket.value : '/join', ticket.value ? 'PUT' : 'POST',
      {
        call_id: submissionId, source, points: points.value,
        emotion_model: r.emotion_model, transcript: r.transcript,
        emotion: r.emotion_prediction.emotion, confidence: r.emotion_prediction.confidence,
      },
    )
    toast(row.id + (ticket.value ? ' 已更新排队结果' : ' 已加入客服队列'))
    ticket.value = sent.value = row.id
  } catch (e) {
    toast(e instanceof Error ? e.message : '入队失败，请重试')
  } finally {
    busy.value = ''
  }
}
async function copy(value: string) {
  try {
    await navigator.clipboard.writeText(value)
    toast('已复制')
  } catch {
    toast('请选中文本手动复制')
  }
}
function edit() {
  editing.value = !editing.value
  if (!editing.value && text.value !== result.value?.transcript) {
    corrected.value = true
    result.value = undefined
    sent.value = ''
    if (status.online) analyze()
  }
}
</script>

<template>
  <section class="title">
    <h1>实时通话</h1>
    <div class="actions">
      <label class="btn"
        ><FileAudio /><select
          aria-label="预设案例"
          :disabled="frozen"
          :value="preset"
          @change="example(Number(($event.target as HTMLSelectElement).value))"
        >
          <option disabled :value="-1">预设案例</option>
          <optgroup label="实录精选">
            <option v-for="(r, i) in recordings" :key="r.id" :value="samples.zh_svm.length + i">实录 · {{ r.title }}</option>
          </optgroup>
          <option v-for="(s, i) in samples[model === 'zh_cnn' ? 'zh_svm' : model]" :value="i">案例 · {{ s.title }}</option>
        </select></label
      >
      <button class="btn" :disabled="frozen" @click="picker?.click()"><Upload />上传音频</button>
      <input ref="picker" type="file" hidden accept=".wav,.flac,.ogg,.aif,.aiff" @change="upload" />
      <button
        class="btn primary"
        :class="{ danger: recording }"
        :disabled="!!busy"
        @click="recording ? stop() : start()"
      >
        <component :is="recording ? Square : Mic" />{{ recording ? '结束录音' : '开始录音' }}
      </button>
    </div>
  </section>
  <div class="alert" v-if="error" role="alert">{{ error }}</div>
  <div class="columns">
    <div class="stack">
      <section class="card audio">
        <div class="row">
          <h2><AudioLines />通话音频</h2>
          <span class="tag" :class="{ danger: recording }"
            ><i class="dot" />{{
              busy ||
              (recording
                ? live
                  ? '实时分析中'
                  : '录音中'
                : playing
                  ? '播放中'
                  : preset >= 0
                    ? '预设回放'
                    : '本地音频')
            }}</span
          >
        </div>
        <audio
          ref="player"
          :src="source || undefined"
          @timeupdate="!recording && player && (position = player.currentTime)"
          @play="playing = true"
          @pause="playing = false"
          @ended="playing = false"
        />
        <div class="wave" @click="seek" title="点击波形跳转">
          <i
            v-for="(h, i) in bars"
            :key="i"
            :style="{ height: Math.max(h * 96, 4) + '%' }"
            :class="{ past: i / bars.length < progress }"
          />
          <span class="head" v-if="progress > 0" :style="{ left: 100 * progress + '%' }" />
        </div>
        <div class="row controls">
          <button
            class="round"
            :disabled="!source || recording"
            @click="play"
            :aria-label="playing ? '暂停' : '播放'"
          >
            <Pause v-if="playing" fill="currentColor" /><Play v-else fill="currentColor" />
          </button>
          <strong
            >{{ clock(position) }} <span v-if="!recording"> / {{ clock(duration) }}</span></strong
          >
          <span class="filename">{{ title }}</span>
          <button class="speed" :disabled="recording" @click="changeSpeed" title="切换播放速度">
            {{ speed }}×
          </button>
          <button
            class="icon"
            aria-label="静音切换"
            @click="player && (player.muted = !player.muted)"
            :class="{ dim: player?.muted }"
          >
            <Volume2 />
          </button>
        </div>
      </section>
      <section class="card">
        <div class="row">
          <h2><MessageSquareText />通话转写</h2>
          <div class="actions">
            <small>{{
              corrected
                ? '人工修订'
                : preset >= 0
                  ? preset >= samples.zh_svm.length ? '录音转写' : '案例原文'
                  : status.asr
                    ? 'Whisper · 中文'
                    : '手动补充'
            }}</small>
            <button
              class="icon"
              :disabled="frozen"
              @click="edit"
              :aria-label="editing ? '保存文本' : '编辑文本'"
            >
              <Check v-if="editing" /><PenLine v-else />
            </button>
            <button class="icon" @click="copy(text)" aria-label="复制文本" :disabled="!text">
              <Copy />
            </button>
          </div>
        </div>
        <textarea
          v-if="editing"
          v-model="text"
          placeholder="输入或修正客户原话，点击右上角对勾保存"
          aria-label="转写文字"
        />
        <p v-else class="transcript">
          <template v-for="(part, i) in spans"
            ><mark v-if="i % 2">{{ part }}</mark
            ><template v-else>{{ part }}</template></template
          >
          <span class="muted" v-if="!text">{{
            recording && status.asr ? '正在等待语音片段…' : '暂无转写，可点击编辑按钮补充文本。'
          }}</span>
        </p>
        <div class="keywords">
          <small>风险词</small><span v-for="word in terms">{{ word }}</span
          ><small v-if="!terms.length">{{ result ? '未命中' : '待分析' }}</small>
        </div>
      </section>
      <section class="card trend">
        <div class="row">
          <h2><Activity />情绪趋势</h2>
          <small :title="callId ? '通话编号 ' + callId : ''">
            {{ trend?.label ?? (sampling ? '分段分析中' : '情绪概率') }}
            <template v-if="trend && trend.window_size >= 3"> · 风险 {{ percent(trend.score) }}</template>
            · {{ points.length }} 个片段
          </small>
        </div>
        <Trend :points="points" />
      </section>
    </div>
    <div class="stack">
      <section class="card route">
        <div class="row">
          <h2><Waypoints />路由建议</h2>
          <small>{{ recording ? '最近片段' : snapshot ? '预设结果' : '整段分析' }}</small>
        </div>
        <div v-if="route" class="summary">
          <div>
            <h3>{{ route.route_zh }}</h3>
            <p>
              {{ route.urgent ? '紧急 · ' : '' }}建议安排{{ route.recommended_agent }}
            </p>
          </div>
          <div class="gauge" :style="{ '--score': route.routing_score * 360 + 'deg' }">
            <div>
              <b>{{ Math.round(100 * route.routing_score) }}</b
              ><small>风险评分</small>
            </div>
          </div>
        </div>
        <small v-if="result">{{ breakdown(result) }} 分{{ route?.urgent ? ' · 紧急置顶为 100 分' : '' }}</small>
        <p v-if="result" class="reason">{{ reasons(result).join('，') }}</p>
        <p v-else class="placeholder">{{ busy || '等待通话分析结果' }}</p>
        <button class="btn primary wide" :disabled="!result || frozen || editing" @click="enqueue">
          <Headphones />{{ sent ? '查看客服队列' : ticket ? '更新排队结果' : offlineDemo() ? '加入离线演示队列' : '加入客服队列' }}<ChevronRight />
        </button>
      </section>
      <section class="card">
        <div class="row model-row">
          <h2><ChartNoAxesColumn />情绪识别</h2>
          <div class="switch" role="group" aria-label="情绪识别模型">
            <button
              v-for="key in activeModels"
              :key="key"
              :aria-pressed="model === key"
              :disabled="frozen || editing"
              @click="model = key"
              :class="{ active: model === key }"
            >
              {{ modelName(key) }}
            </button>
          </div>
        </div>
        <p v-if="status.online && !status.models[model]" class="warn">
          后端未找到{{ modelName(model) }}权重，请检查服务版本或切换模型。
        </p>
        <template v-if="emotion">
          <div class="emotion">
            <b>{{ emotion.emotion_zh }}</b
            ><span
              >置信度 <strong>{{ percent(emotion.confidence) }}</strong></span
            >
          </div>
          <div v-for="(e, i) in emotions" class="prob">
            <span>{{ names[e] }}</span>
            <div><i :style="{ background: colors[i], width: percent(emotion.probabilities[e]) }" /></div>
            <strong>{{ percent(emotion.probabilities[e]) }}</strong>
          </div>
        </template>
        <div v-else class="placeholder">暂无识别结果</div>
        <button
          class="btn wide retry"
          :disabled="!file || frozen || editing || !status.online"
          @click="analyze()"
        >
          <RefreshCw />{{
            busy || (status.online ? (result ? '重新分析' : '开始分析') : '离线 · 等待分析服务')
          }}
        </button>
      </section>
      <section class="card script">
        <div class="row">
          <h2><Headphones />推荐话术</h2>
          <button
            class="icon"
            :disabled="!route"
            @click="route && copy(route.recommended_script)"
            aria-label="复制话术"
          >
            <Copy />
          </button>
        </div>
        <p>{{ route?.recommended_script || '完成分析后显示建议话术' }}</p>
      </section>
    </div>
  </div>
  <p class="note foot">
    实录精选使用本地录音，由所选模型实时分析。原有合成案例含预计算结果。上传支持 WAV、FLAC、OGG、AIFF，最大 25 MB。录音最长 10 分钟。
  </p>
</template>
