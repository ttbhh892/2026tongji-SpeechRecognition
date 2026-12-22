<script setup lang="ts">
import { computed, ref } from 'vue'
import report from '../../results/routing/ablation.json'
import { modelName, percent } from './state'

const index = ref(report.thresholds.findIndex((r) => r.threshold === 0.47))
const gate = ref(report.gates.findIndex((r) => r.medium === 0.4))
const selected = computed(() => report.thresholds[index.value])
const review = computed(() => report.gates[gate.value])
const metrics = [
  { key: 'recall', title: '自动召回率', color: '#087e70' },
  { key: 'false_rate', title: '误升级率', color: '#d46232' },
  { key: 'review_rate', title: '人工复核比例', color: '#6675be' },
] as const
const total = report.methods[0]
const noiseNames: Record<string, string> = { speech: '背景人声', clicks: '模拟按键', phone: '电话信道' }
</script>

<template>
  <section class="card experiment">
    <h2>路由消融实验</h2>
    <p class="note">独立模拟集 · {{ total.n }} 条人工构造案例，其中 {{ total.positives }} 条预期优先、{{ total.negatives }} 条非优先。使用固定输入和 SVM 门槛，不随上方模型切换。</p>
    <div class="scroll">
      <table>
        <thead><tr><th>方法</th><th v-for="m in metrics">{{ m.title }}</th><th>优先命中</th><th>误升级</th></tr></thead>
        <tbody>
          <tr v-for="row in report.methods" :key="row.method">
            <td><b>{{ row.method }}</b> {{ row.label }}</td>
            <td v-for="m in metrics">
              <div class="measure"><span class="track"><i :style="{ width: percent(row[m.key]), background: m.color }" /></span>{{ percent(row[m.key]) }}</div>
            </td>
            <td>{{ row.tp }} / {{ row.positives }}</td><td>{{ row.fp }} / {{ row.negatives }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">D+ 是额外对照组。与 E 相比只关闭置信度门控。转入复核的高风险案例不计入自动命中。</p>
    <div class="controls-grid">
      <div>
        <label>优先分数门槛 <b>{{ selected.threshold.toFixed(2) }}</b>
          <input type="range" min="0" :max="report.thresholds.length - 1" v-model.number="index" />
        </label>
        <p>自动召回 {{ percent(selected.recall) }} · 误升级 {{ percent(selected.false_rate) }}</p>
        <small>固定复核门槛 0.40，保留紧急语义和投诉规则。</small>
      </div>
      <div>
        <label>复核置信度门槛 <b>{{ review.medium.toFixed(2) }}</b>
          <input type="range" min="0" :max="report.gates.length - 1" v-model.number="gate" />
        </label>
        <p>人工复核 {{ review.reviews }} 条 · 其中高风险 {{ review.positive_reviews }} 条</p>
        <small>固定优先门槛 0.47。两项实验分别回放，不修改在线配置。</small>
      </div>
    </div>
  </section>
  <section class="card experiment">
    <h2>音频扰动测试</h2>
    <p class="note">3 条中文合成录音 · 各列统计与无扰动版本不同的条数。两模型共用 Whisper 转写，稳定性不代表准确率。</p>
    <div class="scroll">
      <table>
        <thead><tr><th>模型</th><th>条件</th><th>转写变化</th><th>情绪变化</th><th>队列变化</th></tr></thead>
        <tbody><tr v-for="r in report.noise" :key="r.model + r.condition">
          <td>{{ modelName(r.model) }}</td><td>{{ noiseNames[r.condition] }}</td>
          <td>{{ r.transcript_changes }} / {{ r.n }}</td><td>{{ r.emotion_changes }} / {{ r.n }}</td><td>{{ r.route_changes }} / {{ r.n }}</td>
        </tr></tbody>
      </table>
    </div>
  </section>
</template>

<style scoped>
.experiment { margin-top: 20px; }
.measure { display: flex; gap: 10px; align-items: center; font-variant-numeric: tabular-nums; }
.track { width: 86px; height: 8px; background: #edf1f5; border-radius: 6px; }
.track i { display: block; height: 100%; border-radius: inherit; }
.controls-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%,300px),1fr)); gap: 20px; margin-top: 18px; }
.controls-grid > div { padding: 16px; border-radius: 12px; background: #f4f8fa; line-height: 1.8; }
.controls-grid input { display: block; margin: 12px 0; width: 100%; accent-color: #087e70; }
.controls-grid b { float: right; }
</style>
