<script setup lang="ts">
import { computed, ref } from 'vue'
import { colors, emotions, names, clock, percent, type Point } from './state'
defineProps<{ points: Point[] }>()
const visible = ref([...emotions])
const focus = ref(-1)
const enabled = computed(() => emotions.filter((e) => visible.value.includes(e)))
</script>
<template>
  <div class="legend">
    <label v-for="(e, i) in emotions" :key="e" :class="{ dim: !visible.includes(e) }">
      <input type="checkbox" v-model="visible" :value="e" /><i :style="{ background: colors[i] }" />{{
        names[e]
      }}
    </label>
  </div>
  <div class="plot" v-if="points.length" @mouseleave="focus = -1">
    <div v-for="n in [100, 75, 50, 25, 0]" :key="n" class="gridline" :style="{ top: 100 - n + '%' }">
      <span>{{ n }}%</span>
    </div>
    <svg viewBox="0 0 100 100" preserveAspectRatio="none">
      <polyline
        v-for="e in enabled"
        :key="e"
        :stroke="colors[emotions.indexOf(e)]"
        stroke-width="2.2"
        fill="none"
        stroke-linejoin="round"
        vector-effect="non-scaling-stroke"
        :points="
          points
            .map((p) => [(100 * p.time) / points.at(-1)!.time, 100 - 100 * p.values[e]].join(','))
            .join(' ')
        "
      />
    </svg>
    <div
      v-for="(p, i) in points"
      :key="i"
      class="tick"
      :style="{ left: (100 * p.time) / points.at(-1)!.time + '%' }"
      @mouseenter="focus = i"
      @click="focus = i"
    >
      <span
        v-if="i % Math.ceil(points.length / 6) === 0"
        :class="{ minor: i % Math.ceil((points.length / 6) * 2) !== 0 }"
        >{{ clock(p.time) }}</span
      >
      <template v-if="points.length < 20 || focus === i">
        <i
          v-for="e in enabled"
          :key="e"
          :style="{ bottom: 100 * p.values[e] + '%', borderColor: colors[emotions.indexOf(e)] }"
        />
      </template>
      <div
        v-if="focus === i"
        class="tip"
        :style="i > points.length / 2 ? { right: '4px' } : { left: '4px' }"
      >
        {{ clock(p.time) }}
        <div v-for="e in enabled" :key="e">{{ names[e] }} {{ percent(p.values[e]) }}</div>
      </div>
    </div>
  </div>
  <div class="placeholder" v-else>录音分段分析后显示情绪变化</div>
</template>
