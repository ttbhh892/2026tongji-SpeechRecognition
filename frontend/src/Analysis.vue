<script setup lang="ts">
import { computed, ref, watch, onMounted, onUnmounted, onActivated } from 'vue'
import { Grid3X3, ChartSpline, ChartColumn } from 'lucide-vue-next'
import { init, use, type ECharts } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { TooltipComponent, GridComponent, LegendComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import Experiments from './Experiments.vue'
import zh_svm from '../../results/emotiontalk_svm/metrics.json'
import zhPoint from '../../results/emotiontalk_svm/operating_point.json'
import svm from '../../results/svm/metrics.json'
import cnn from '../../results/cnn/metrics.json'
import curves from '../../results/routing/threshold_sensitivity.json'
import { modelName, percent, emotions, names, type Model } from './state'
use([LineChart, TooltipComponent, GridComponent, LegendComponent, SVGRenderer])
const model = ref<Model>('zh_svm')
const models = { zh_svm, svm, cnn }
const operatingPoints = { zh_svm: zhPoint.high_threshold, svm: 0.50, cnn: 0.70 }
const corpus = computed(() => model.value === 'zh_svm' ? 'EmotionTalk 中文' : 'CREMA-D 与 RAVDESS 英文')
const stats = computed(() => models[model.value].test_overall)
const results = computed(() => curves.models[model.value].threshold_results)
const defaultIndex = () => Math.max(0, results.value.findIndex((r) => r.threshold === operatingPoints[model.value]))
const intensity = (count: number, row: number[]) => count / Math.max(1, row.reduce((a, b) => a + b, 0))
const level = ref(defaultIndex())
const item = computed(() => results.value[level.value])
declare const __REVIEW__: Record<Model, number>
const review = computed(() => __REVIEW__[model.value])
const container = ref<HTMLElement>()
let chart: ECharts
let observer: ResizeObserver
function draw() {
  const series = [
    ['recall', '高风险召回率'],
    ['false_route_rate', '误升级率'],
    ['miss_rate', '漏转率'],
  ] as const
  chart.setOption({
    animation: false,
    color: ['#0b9281', '#e77f50', '#7990dd'],
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => v + '%' },
    legend: { bottom: 0, icon: 'circle', itemWidth: 8, itemGap: 20 },
    grid: { top: 18, left: 45, right: 20, bottom: 62 },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: results.value.map((x) => x.threshold.toFixed(2)),
    },
    yAxis: {
      type: 'value',
      max: 100,
      axisLabel: { formatter: '{value}%' },
      splitLine: { lineStyle: { color: '#e9eef0' } },
    },
    series: series.map(([key, name]) => ({
      type: 'line',
      name,
      symbol: 'circle',
      symbolSize: 7,
      data: results.value.map((x) => +(100 * x[key]).toFixed(2)),
    })),
  })
}
onMounted(() => {
  chart = init(container.value!, undefined, { renderer: 'svg' })
  observer = new ResizeObserver(() => {
    if (container.value?.offsetWidth) chart.resize()
  })
  observer.observe(container.value!)
  draw()
})
watch(model, () => {
  level.value = defaultIndex()
  draw()
})
onActivated(() => chart?.resize())
onUnmounted(() => {
  observer?.disconnect()
  chart?.dispose()
})
</script>
<template>
  <section class="title">
    <div>
      <h1>数据分析</h1>
      <p>{{ corpus }}测试集 · {{ stats.num_samples.toLocaleString('zh-CN') }} 条语音</p>
    </div>
    <div class="switch" role="group" aria-label="实验模型">
      <button v-for="(_, key) in models" :key="key" :aria-pressed="model === key" :class="{ active: model === key }" @click="model = key">
        {{ modelName(key) }}
      </button>
    </div>
  </section>
  <div class="cards">
    <div
      class="card count"
      v-for="(val, title) in {
        准确率: stats.accuracy,
        'Macro-F1': stats.macro_f1,
        '加权 F1': stats.weighted_f1,
        建议人工关注比例: review,
      }"
    >
      <span>{{ title }}</span
      ><strong>{{ percent(val, 2) }}</strong>
    </div>
  </div>
  <div class="columns analysis">
    <section class="card">
      <h2><Grid3X3 />混淆矩阵</h2>
      <p class="note">行是真实类别，列是预测类别。数字为条数，颜色越深表示占该行的比例越高。</p>
      <div class="matrix">
        <span></span><b v-for="e in emotions">{{ names[e] }}</b>
        <template v-for="(row, i) in stats.confusion_matrix"
          ><b>{{ names[emotions[i]] }}</b
          ><span
            v-for="val in row"
            :title="percent(intensity(val, row))"
            :style="{
              background: 'rgba(5,114,100,' + (0.05 + intensity(val, row) * 0.95) + ')',
              color: intensity(val, row) > 0.62 ? 'white' : '#103d38',
            }"
            >{{ val }}</span
          ></template
        >
      </div>
    </section>
    <section class="card">
      <h2><ChartSpline />单情绪置信度实验</h2>
      <div ref="container" style="height: 265px"></div>
      <label class="row"
        >升级阈值
        <input type="range" v-model.number="level" min="0" :max="results.length - 1" step="1" /><b>{{
          item.threshold.toFixed(2)
        }}</b></label
      >
      <div class="metrics">
        <span
          v-for="(n, k) in {
            高风险召回率: item.recall,
            误升级率: item.false_route_rate,
            升级精确率: item.precision,
          }"
          >{{ k }} <b>{{ percent(n) }}</b></span
        >
      </div>
    </section>
  </div>
  <section class="card">
    <h2><ChartColumn />分类指标</h2>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>模型 / 类别</th>
            <th>精确率</th>
            <th>召回率</th>
            <th>F1</th>
            <th>样本数</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="e in emotions">
            <td>{{ names[e] }}</td>
            <td v-for="k in ['precision', 'recall', 'f1-score'] as const">
              {{ percent(stats.classification_report[e][k], 2) }}
            </td>
            <td>{{ stats.classification_report[e].support }}</td>
          </tr>
          <tr v-for="(v, k) in models">
            <th>{{ modelName(k) }} 宏平均</th>
            <td v-for="m in ['precision', 'recall', 'f1-score'] as const">
              {{ percent(v.test_overall.classification_report['macro avg'][m], 2) }}
            </td>
            <td>{{ v.test_overall.num_samples }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      中文与英文模型使用不同测试集，宏平均仅供各自参考。阈值实验将愤怒和紧张视为高风险，仅反映测试集敏感性。人工关注比例按置信度低于
      0.40 的样本计算，与升级阈值独立，未统计实际人工操作。
    </p>
  </section>
  <Experiments />
</template>
