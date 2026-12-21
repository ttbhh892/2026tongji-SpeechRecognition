<script setup lang="ts">
import { onActivated, ref } from 'vue'
import { History, Search, X } from 'lucide-vue-next'
import { modelName, request, percent } from './state'

type Row = {
  call_id: string; started_at: string; source: string; model: string; status: string
  ticket: string | null; queue_status: string | null; route: string | null; segment_count: number
}
type Detail = {
  call_id: string; transcript?: string; ended_at?: string
  queue?: { evidence: { transcript: string }; ticket: string; state: string }
  segments: { segment_id: number; start_sec: number; end_sec: number; transcript: string; trend: { label: string } }[]
  events: { id: number; at: string; event: string; agent?: string; segment?: number
    decision: { route_zh: string; routing_score: number; reasons: string[]; wait_seconds: number } }[]
}
const labels: Record<string, string> = {
  upload: '录音上传', stream: '实时录音', active: '录音中', ended: '已结束', interrupted: '已中断',
  waiting: '等待中', serving: '接待中', finished: '已完成', cancelled: '已撤回', segment: '片段分析',
  analysis: '整段分析', joined: '已入队', updated: '更正分析', accepted: '坐席接入', rerouted: '队列调整',
}
const date = (value: string) => new Date(value).toLocaleString('zh-CN', { hour12: false })
const rows = ref<Row[]>([])
const detail = ref<Detail>()
const total = ref(0)
const page = ref(0)
const size = 15
const input = ref('')
const query = ref('')
const error = ref('')
const loading = ref(false)
async function load(index: number, term = query.value) {
  if (loading.value) return
  loading.value = true
  error.value = ''
  detail.value = undefined
  try {
    const r = await request('history?' + new URLSearchParams({
      q: term, limit: String(size), offset: String(index * size),
    }))
    rows.value = r.items
    total.value = r.total
    query.value = term
    page.value = index
  } catch {
    rows.value = []
    total.value = 0
    error.value = '历史记录读取失败，请检查后端连接'
  } finally { loading.value = false }
}
async function inspect(id: string) {
  if (loading.value) return
  error.value = ''
  loading.value = true
  try { detail.value = await request('history/' + encodeURIComponent(id)) }
  catch { error.value = '无法读取通话详情，请刷新列表' }
  finally { loading.value = false }
}
onActivated(() => load(0, input.value))
</script>
<template>
  <section class="title">
    <div><h1>通话历史</h1><p>共 {{ total }} 条记录 · 时间按本地时区显示</p></div>
    <form class="actions" @submit.prevent="load(0, input)">
      <input class="btn" type="search" v-model="input" maxlength="128" placeholder="转写内容、通话编号或票号" aria-label="搜索历史" />
      <button class="btn primary" :disabled="loading"><Search />查询</button>
    </form>
  </section>
  <section class="card">
    <div class="scroll">
      <table>
        <thead><tr><th>开始时间</th><th>来源</th><th>通话编号 / 票号</th><th>模型</th><th>片段</th><th>最近决策</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="row in rows" :key="row.call_id">
            <td>{{ date(row.started_at) }}</td>
            <td>{{ labels[row.source] ?? row.source }}</td>
            <td :title="row.call_id">{{ row.ticket || row.call_id.slice(0, 12) }}</td>
            <td>{{ modelName(row.model) }}</td>
            <td>{{ row.segment_count }}</td>
            <td>{{ row.route || '—' }}</td>
            <td>{{ labels[row.queue_status || row.status] }}</td>
            <td><button class="btn" :disabled="loading" @click="inspect(row.call_id)">详情</button></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-if="error || !rows.length" class="placeholder">{{ error || (loading ? '读取中…' : '暂无符合条件的记录') }}</p>
    <div class="row pages" v-if="total > size">
      <button class="btn" :disabled="loading || !page" @click="load(page - 1)">上一页</button>
      <small>第 {{ page + 1 }} 页</small>
      <button class="btn" :disabled="loading || (page + 1) * size >= total" @click="load(page + 1)">下一页</button>
    </div>
  </section>
  <div v-if="detail" class="shade" @click.self="detail = undefined" @keydown.esc="detail = undefined">
    <section class="card dialog" role="dialog" aria-label="通话详情">
      <div class="row"><h2><History />通话详情</h2><button class="btn icon" @click="detail = undefined" aria-label="关闭"><X /></button></div>
      <p>{{ detail.call_id }} {{ detail.queue?.ticket }}</p>
      <p v-if="detail.transcript || detail.queue?.evidence.transcript">{{ detail.transcript || detail.queue?.evidence.transcript }}</p>
      <h3>路由与接待记录</h3>
      <article v-for="e in detail.events" :key="e.id">
        <small>{{ date(e.at) }} · {{ labels[e.event] }} {{ e.agent }} · 等待 {{ e.decision.wait_seconds }} 秒</small>
        <div>{{ e.decision.route_zh }} · {{ percent(e.decision.routing_score) }} · {{ e.decision.reasons.join('，') }}</div>
      </article>
      <p v-if="!detail.events.length">暂无路由决策</p>
      <h3 v-if="detail.segments.length">分段转写</h3>
      <article v-for="s in detail.segments" :key="s.segment_id">
        <small>{{ s.start_sec }}–{{ s.end_sec }} 秒 · {{ s.trend.label }}</small>
        <div>{{ s.transcript || '未转写' }}</div>
      </article>
    </section>
  </div>
</template>
<style scoped>
article { border-top: 1px solid var(--edge); padding: 12px 0; line-height: 1.65; overflow-wrap: anywhere; }
h3, .pages { margin-top: 18px; }
input.btn { width: 240px; cursor: text; }
</style>
