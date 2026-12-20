<script setup lang="ts">
import { onMounted, onUnmounted } from 'vue'
import { History, AudioLines, ListOrdered, ChartNoAxesCombined, RefreshCw } from 'lucide-vue-next'
import { refresh, status, notice, toast } from './state'
let timer: number
onMounted(() => {
  refresh()
  timer = window.setInterval(refresh, 30000)
})
onUnmounted(() => clearInterval(timer))
async function check() {
  await refresh()
  toast(
    status.online
      ? status.asr
        ? '服务在线，支持中文转写'
        : '服务在线，未启用自动转写'
      : '未连接 8000 端口，预设案例仍可回放',
  )
}
</script>
<template>
  <header>
    <div class="wrap top">
      <div class="brand">
        <svg aria-hidden="true" width="38" height="38" viewBox="0 0 40 40">
          <rect width="40" height="40" rx="12" fill="#087e70" />
          <path
            d="M8 18v5m6-11v16m6-20v24m6-18v12m6-9v5"
            stroke="#fff"
            stroke-width="3.4"
            stroke-linecap="round"
          /></svg
        >EmoRoute
      </div>
      <nav>
        <RouterLink to="/"><AudioLines />实时通话</RouterLink>
        <RouterLink to="/queue"><ListOrdered />客服队列</RouterLink>
        <RouterLink to="/analysis"><ChartNoAxesCombined />数据分析</RouterLink>
        <RouterLink to="/history"><History />通话历史</RouterLink>
      </nav>
      <button class="status" @click="check" title="重新检测后端连接">
        <i class="dot" :class="{ ok: status.online }" />{{
          !status.ready ? '连接中' : status.online ? '服务在线' : '离线演示'
        }}<RefreshCw :size="14" />
      </button>
    </div>
  </header>
  <main class="wrap">
    <RouterView v-slot="{ Component }"
      ><KeepAlive><component :is="Component" /></KeepAlive
    ></RouterView>
  </main>
  <div class="toast" v-if="notice" role="status">{{ notice }}</div>
</template>
