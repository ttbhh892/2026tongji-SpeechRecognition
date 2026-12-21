<script setup lang="ts">
import { ref, computed, onActivated, onDeactivated, watch } from 'vue'
import { Users, Headphones, ListFilter, X, Clock3 } from 'lucide-vue-next'
import {
  demoQueue, clock, percent, reasons, toast, status, offlineDemo, modelName,
  queueRequest, breakdown, agent, type QueueSnapshot, type Entry,
} from './state'
import Trend from './Trend.vue'

const now = ref(Date.now())
const syncedAt = ref(Date.now())
const shared = ref<QueueSnapshot>({ waiting: [], serving: [], revision: 0 })
const sync = ref('连接中')
const demo = computed(offlineDemo)
let timer: number | undefined
let retry: number | undefined
let socket: WebSocket | undefined

function apply(snapshot: QueueSnapshot) {
  syncedAt.value = now.value = Date.now()
  shared.value = snapshot
}
function connect() {
  if (timer === undefined || demo.value || socket || !status.ready) return
  const url = new URL('/api/queue/stream', location.href)
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
  const ws = new WebSocket(url)
  socket = ws
  ws.onmessage = (event) => {
    if (socket !== ws) return
    apply(JSON.parse(event.data))
    sync.value = '实时同步'
  }
  ws.onclose = async () => {
    if (socket !== ws) return
    sync.value = '同步中断，正在重连'
    try {
      const snapshot = await queueRequest<QueueSnapshot>()
      if (socket === ws) {
        apply(snapshot)
        sync.value = '定时同步'
      }
    } catch { /* Keep the last snapshot until reconnection. */ }
    if (socket !== ws) return
    socket = undefined
    retry = window.setTimeout(connect, 4000)
  }
}
onActivated(() => {
  now.value = Date.now()
  timer = window.setInterval(() => (now.value = Date.now()), 1000)
  connect()
})
watch([() => status.ready, demo], connect)
onDeactivated(() => {
  clearInterval(timer)
  clearTimeout(retry)
  timer = undefined
  socket?.close()
  socket = undefined
  sync.value = '连接中'
  detailId.value = ''
})

const tabs = ['全部', '优先队列', '人工复核', '关注队列', '普通队列']
const selected = ref('全部')
const detailId = ref('')
const waiting = computed(() => demo.value
  ? demoQueue.value.filter((x) => !x.handled).sort((a, b) =>
      Number(b.result.routing.urgent) - Number(a.result.routing.urgent) ||
      tabs.indexOf(a.result.routing.route_zh) - tabs.indexOf(b.result.routing.route_zh) ||
      b.result.routing.routing_score - a.result.routing.routing_score || a.since - b.since)
  : shared.value.waiting)
const detail = computed(() => waiting.value.find((x) => x.id === detailId.value))
const filter = (tab: string) =>
  waiting.value.filter((x) => tab === '全部' || x.result.routing.route_zh === tab)
const rows = computed(() => filter(selected.value))
const occupied = computed(() => shared.value.serving.some((x) => x.agent === agent))
const pending = ref(false)
function waitTime(item: Entry) {
  const seconds = demo.value ? (now.value - item.since) / 1000
    : item.result.routing.wait_seconds + (now.value - syncedAt.value) / 1000
  return clock(Math.max(0, seconds))
}
async function act(item: Entry, action: 'accept' | 'finish' | 'cancel') {
  if (pending.value) return
  if (demo.value) {
    item.handled = true
    detailId.value = ''
    toast('已模拟接入坐席')
    return
  }
  pending.value = true
  try {
    if (action === 'cancel') await queueRequest('/' + item.id, 'DELETE')
    else await queueRequest('/' + item.id + '/' + action, 'POST', { agent })
    detailId.value = ''
    toast(item.id + { accept: ' 已接入', finish: ' 已结束', cancel: ' 已撤回' }[action])
  } catch (e) {
    toast(e instanceof Error ? e.message : '操作失败')
  } finally {
    pending.value = false
    if (socket?.readyState !== WebSocket.OPEN) {
      const snapshot = await queueRequest<QueueSnapshot>().catch(() => null)
      if (snapshot && socket?.readyState !== WebSocket.OPEN) apply(snapshot)
    }
  }
}
</script>
<template>
  <section class="title">
    <div>
      <h1>客服队列</h1>
      <p>{{ demo ? '离线演示 · 仅本页有效' : '坐席 ' + agent + ' · ' + sync }}</p>
    </div>
    <RouterLink class="btn primary" to="/"><Headphones />新通话</RouterLink>
  </section>
  <section v-if="!demo && shared.serving.length" class="card serving">
    <h2><Headphones />正在接待 <small>{{ shared.serving.length }}</small></h2>
    <div class="row" v-for="item in shared.serving" :key="item.id">
      <span>{{ item.id }} · {{ item.source }}</span>
      <button v-if="item.agent === agent" class="btn" :disabled="pending" @click="act(item, 'finish')">结束通话</button>
      <small v-else>{{ item.agent }} 接待中</small>
    </div>
  </section>
  <div class="cards">
    <button
      v-for="t in tabs.slice(1)"
      :key="t"
      class="card count"
      @click="selected = t"
      :class="{ selected: t === selected }"
    >
      <span>{{ t }}</span
      ><strong>{{ filter(t).length }}</strong>
    </button>
  </div>
  <section class="card">
    <div class="row">
      <h2>
        <Users />等待接入 <small>{{ waiting.length }}</small>
      </h2>
      <label class="btn"
        ><ListFilter /><select v-model="selected" aria-label="筛选队列">
          <option v-for="t in tabs">{{ t }}</option>
        </select></label
      >
    </div>
    <div class="scroll queue">
      <table>
        <thead>
          <tr>
            <th>通话编号</th>
            <th>等待时间</th>
            <th>当前情绪</th>
            <th>情绪趋势</th>
            <th>风险评分</th>
            <th>路由去向</th>
            <th>推荐坐席</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="x in rows" :key="x.id">
            <td>
              <button class="link" @click="detailId = x.id">{{ x.id }}</button><small>{{ x.source }}</small>
            </td>
            <td><Clock3 :size="14" /> {{ waitTime(x) }}</td>
            <td>
              {{ x.result.emotion_prediction.emotion_zh
              }}<small v-if="x.result.routing.urgent" class="warn">紧急</small>
            </td>
            <td>
              <button class="link" @click="detailId = x.id" title="查看负面情绪概率及趋势">
                <svg v-if="x.points.length > 1" width="72" height="30" viewBox="0 0 72 30">
                  <polyline
                    :points="
                      x.points
                        .map((p, i) =>
                          [(i * 72) / (x.points.length - 1), 2 + 26 * p.values.neutral].join(','),
                        )
                        .join(' ')
                    "
                    stroke="currentColor"
                    stroke-width="2"
                    fill="none"
                  />
                </svg>
                <span v-else>单段</span>
              </button>
            </td>
            <td>{{ (x.result.routing.routing_score * 100).toFixed(1) }}</td>
            <td>
              <b class="tag" :class="x.result.routing.route">{{ x.result.routing.route_zh }}</b>
            </td>
            <td>
              {{ x.result.routing.recommended_agent }}
            </td>
            <td>
              <button class="btn" @click="detailId = x.id">查看</button>
              <button class="btn primary" :disabled="pending || occupied" @click="act(x, 'accept')">接入</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="placeholder" v-if="!rows.length">当前没有符合条件的通话</div>
    <p class="note">
      趋势线显示非中性情绪的合计概率。紧急通话优先显示，每通电话仅属于一个队列。{{ demo ? '刷新后恢复预设队列。' : '每 15 秒按等待时间重算。' }}
    </p>
  </section>
  <div v-if="detail" class="shade" @click.self="detailId = ''" @keydown.esc="detailId = ''">
    <section class="card dialog">
      <div class="row">
        <h2>{{ detail.id }} · {{ detail.result.routing.route_zh }}</h2>
        <button class="icon" @click="detailId = ''" aria-label="关闭"><X /></button>
      </div>
      <p>{{ detail.result.transcript || '无转写文本' }}</p>
      <Trend :points="detail.points" />
      <p>{{ breakdown(detail.result) }} 分{{ detail.result.routing.urgent ? ' · 紧急置顶为 100 分' : '' }}</p>
      <p>{{ reasons(detail.result).join('，') }}</p>
      <p>
        {{ modelName(detail.result.emotion_model) }} · 置信度 {{ percent(detail.result.emotion_prediction.confidence) }} ·
        {{ detail.result.routing.recommended_script }}
      </p>
      <button class="btn primary wide" :disabled="pending || occupied" @click="act(detail, 'accept')">接入通话</button>
      <button v-if="!demo" class="btn wide" :disabled="pending" @click="act(detail, 'cancel')">撤回排队</button>
    </section>
  </div>
</template>
<style scoped>
.serving { margin-bottom: 16px; }
.serving .row { margin-top: 12px; flex-wrap: wrap; }
.dialog .btn + .btn { margin-top: 8px; }
</style>
