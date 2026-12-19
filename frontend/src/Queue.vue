<script setup lang="ts">
import { ref, computed, onUnmounted } from 'vue'
import { Users, Headphones, ListFilter, X, Clock3 } from 'lucide-vue-next'
import { queue, clock, percent, reasons, toast, type Entry } from './state'
import Trend from './Trend.vue'
const now = ref(Date.now())
const timer = setInterval(() => (now.value = Date.now()), 1000)
onUnmounted(() => clearInterval(timer))
const tabs = ['全部', '高级坐席', '优先队列', '普通队列', '人工关注']
const selected = ref('全部')
const detail = ref<Entry>()
const waiting = computed(() => queue.value.filter((x) => !x.handled))
const filter = (tab: string) =>
  waiting.value.filter(
    (x) =>
      tab === '全部' ||
      (tab === '人工关注' ? x.result.routing.low_confidence : x.result.routing.route_zh === tab),
  )
const rows = computed(() =>
  filter(selected.value).sort(
    (a, b) =>
      tabs.indexOf(a.result.routing.route_zh) - tabs.indexOf(b.result.routing.route_zh) ||
      b.result.routing.routing_score - a.result.routing.routing_score ||
      a.since - b.since,
  ),
)
function take(item: Entry) {
  item.handled = true
  detail.value = undefined
  toast(item.id + ' 已模拟接入坐席')
}
</script>
<template>
  <section class="title">
    <div>
      <h1>客服队列</h1>
      <p>本地队列模拟 · 按路由等级、风险评分和等候时长排序</p>
    </div>
    <RouterLink class="btn primary" to="/"><Headphones />新通话</RouterLink>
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
              <button class="link" @click="detail = x">{{ x.id }}</button><small>{{ x.source }}</small>
            </td>
            <td><Clock3 :size="14" /> {{ clock(Math.max(0, (now - x.since) / 1000)) }}</td>
            <td>
              {{ x.result.emotion_prediction.emotion_zh
              }}<small v-if="x.result.routing.low_confidence" class="warn">需人工关注</small>
            </td>
            <td>
              <button class="link" @click="detail = x" title="查看负面情绪概率及趋势">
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
              {{
                x.result.routing.route === 'senior_agent'
                  ? '高级专员'
                  : x.result.routing.route === 'priority_queue'
                    ? '优先专员'
                    : '常规客服'
              }}
            </td>
            <td>
              <button class="btn" @click="detail = x">查看</button>
              <button class="btn primary" @click="take(x)">接入</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="placeholder" v-if="!rows.length">当前没有符合条件的通话</div>
    <p class="note">
      趋势线显示非中性情绪的合计概率。人工关注是附加标记，会与路由去向重叠。刷新后恢复预设队列。
    </p>
  </section>
  <div v-if="detail" class="shade" @click.self="detail = undefined" @keydown.esc="detail = undefined">
    <section class="card dialog">
      <div class="row">
        <h2>{{ detail.id }} · {{ detail.result.routing.route_zh }}</h2>
        <button class="icon" @click="detail = undefined" aria-label="关闭"><X /></button>
      </div>
      <p>{{ detail.result.transcript || '无转写文本' }}</p>
      <Trend :points="detail.points" />
      <p>{{ reasons(detail.result).join('，') }}</p>
      <p>
        置信度 {{ percent(detail.result.emotion_prediction.confidence) }} ·
        {{ detail.result.routing.recommended_script }}
      </p>
      <button class="btn primary wide" @click="take(detail)">接入通话</button>
    </section>
  </div>
</template>
