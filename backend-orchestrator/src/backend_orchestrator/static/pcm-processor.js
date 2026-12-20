const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 512; // 32 ms @ 16 kHz (1024 bytes)

class PcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = new Int16Array(FRAME_SAMPLES);
    this._offset = 0;
    this._fracIndex = 0;
    this._prevSample = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / TARGET_SAMPLE_RATE;

    // Linearly resample from AudioContext sampleRate to 16 kHz.
    let pos = this._fracIndex;
    while (pos < channel.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx === 0 && this._fracIndex < 0 ? this._prevSample : channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : channel[idx];
      const sample = s0 + (s1 - s0) * frac;

      const clamped = Math.max(-1, Math.min(1, sample));
      this._buffer[this._offset++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (this._offset === FRAME_SAMPLES) {
        let sumSq = 0;
        for (let i = 0; i < FRAME_SAMPLES; i++) {
          const norm = this._buffer[i] / 0x8000;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / FRAME_SAMPLES);
        const out = this._buffer.slice().buffer;
        this.port.postMessage({ type: "audio", buffer: out, rms }, [out]);
        this._offset = 0;
      }

      pos += ratio;
    }

    this._prevSample = channel[channel.length - 1];
    this._fracIndex = pos - channel.length;
    return true;
  }
}

registerProcessor("pcm-processor", PcmProcessor);
