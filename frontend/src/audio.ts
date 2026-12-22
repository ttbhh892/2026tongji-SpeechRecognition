import type { Model, Result } from './state'
const rate = 16000

export function wav(data: Float32Array) {
  const view = new DataView(new ArrayBuffer(44 + data.length * 2))
  function tag(i: number, s: string) {
    for (let j = 0; j < s.length; j++) view.setUint8(i + j, s.charCodeAt(j))
  }
  function word(i: number, n: number) {
    view.setUint16(i, n, true)
  }
  function dword(i: number, n: number) {
    view.setUint32(i, n, true)
  }
  tag(0, 'RIFF')
  dword(4, 36 + data.length * 2)
  tag(8, 'WAVEfmt ')
  dword(16, 16)
  word(20, 1)
  word(22, 1)
  dword(24, rate)
  dword(28, rate * 2)
  word(32, 2)
  word(34, 16)
  tag(36, 'data')
  dword(40, data.length * 2)
  data.forEach((sample, i) => view.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, sample)) * 32767, true))
  return new File([view.buffer], 'recording.wav', { type: 'audio/wav' })
}
export function peaks(data: Float32Array, count = 150) {
  const step = Math.max(1, Math.floor(data.length / count))
  const bars = Array.from({ length: count }, (_, i) => {
    let peak = 0
    for (let j = i * step; j < Math.min((i + 1) * step, data.length); j++)
      peak = Math.max(peak, Math.abs(data[j]))
    return peak
  })
  const max = Math.max(...bars, 0.01)
  return bars.map((p) => Math.pow(p / max, 0.7))
}

export async function capture(block: (pcm: Float32Array) => void, ended: () => void) {
  if (!navigator.mediaDevices) throw new Error('请在 localhost 或 HTTPS 下使用麦克风')
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true },
  })
  let ctx: AudioContext | undefined
  const track = stream.getAudioTracks()[0]
  const close = () => {
    track.stop()
    void ctx?.close()
  }
  try {
    ctx = new AudioContext({ sampleRate: rate })
    await ctx.audioWorklet.addModule('/recorder.js')
    await ctx.resume()
    const node = new AudioWorkletNode(ctx, 'recorder')
    ctx.createMediaStreamSource(stream).connect(node).connect(ctx.destination)
    let done!: () => void
    const drained = new Promise<void>((resolve) => (done = resolve))
    node.port.onmessage = ({ data }) => (data === null ? done() : block(data))
    track.onended = ended
    return async () => {
      node.port.postMessage('flush')
      await Promise.race([drained, new Promise((resolve) => setTimeout(resolve, 400))])
      node.port.onmessage = null
      close()
    }
  } catch (err) {
    close()
    throw err
  }
}

export function connect(model: Model, asr: boolean, receive: (r: Result) => void, fallback: () => void) {
  const url = new URL('/api/stream', location.href)
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
  url.search = new URLSearchParams({ model, asr: String(asr) }).toString()
  const ws = new WebSocket(url)
  let pending = 0,
    closed = false
  let drained: (() => void) | undefined
  ws.onmessage = (event) => {
    pending--
    receive(JSON.parse(event.data))
    if (pending === 0) drained?.()
  }
  ws.onclose = () => {
    drained?.()
    if (!closed) fallback()
  }
  const close = () => {
    closed = true
    ws.onmessage = null
    ws.close()
  }
  return {
    close,
    async finish() {
      if (pending && !closed) {
        await new Promise<void>((resolve) => {
          const timer = window.setTimeout(resolve, 8000)
          drained = () => {
            clearTimeout(timer)
            resolve()
          }
        })
      }
      close()
      return pending === 0
    },
    send(data: Float32Array) {
      if (ws.readyState === 1 && pending < 4) {
        ws.send(wav(data))
        pending++
      } else if (!closed) {
        close()
        fallback()
      }
    },
  }
}
