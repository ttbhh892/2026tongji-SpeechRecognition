// Accumulate mono PCM in the audio thread; send 100 ms blocks to the UI.
class Recorder extends AudioWorkletProcessor {
  constructor() {
    super()
    this.block = new Float32Array(1600)
    this.size = 0
    this.port.onmessage = () => {
      this.port.postMessage(this.block.slice(0, this.size))
      this.port.postMessage(null)
      this.stopped = true
    }
  }
  process(inputs) {
    if (this.stopped) return false
    const input = inputs[0][0]
    if (input)
      for (const value of input) {
        this.block[this.size++] = value
        if (this.size === this.block.length) {
          this.port.postMessage(this.block)
          this.size = 0
        }
      }
    return true
  }
}
registerProcessor('recorder', Recorder)
