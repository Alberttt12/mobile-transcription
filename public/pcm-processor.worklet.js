/**
 * AudioWorkletProcessor running on the dedicated Web Audio rendering thread.
 * Accumulates mono audio frames, downsamples to 16kHz Int16 PCM in 100ms chunks (1,600 samples),
 * and posts zero-copy ArrayBuffers + RMS volume level back to the main thread.
 */
class Pcm16kCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._chunkSamples = 1600; // 100ms at 16kHz
    this._outBuffer = new Int16Array(this._chunkSamples);
    this._outIndex = 0;
    this._resamplePos = 0;
    this._rmsAccum = 0;
    this._rmsCount = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / this._targetRate;

    for (let i = 0; i < channel.length; i++) {
      const s = channel[i];
      this._rmsAccum += s * s;
      this._rmsCount++;
    }

    while (this._resamplePos < channel.length) {
      const idx = Math.min(channel.length - 1, Math.floor(this._resamplePos));
      const sample = Math.max(-1, Math.min(1, channel[idx]));
      this._outBuffer[this._outIndex++] =
        sample < 0 ? sample * 0x8000 : sample * 0x7fff;

      if (this._outIndex >= this._chunkSamples) {
        const rms =
          this._rmsCount > 0
            ? Math.min(1, Math.sqrt(this._rmsAccum / this._rmsCount) * 3.2)
            : 0;
        const payload = this._outBuffer.slice(0);
        this.port.postMessage(
          {
            pcmBuffer: payload.buffer,
            rms,
          },
          [payload.buffer]
        );
        this._outIndex = 0;
        this._rmsAccum = 0;
        this._rmsCount = 0;
      }

      this._resamplePos += ratio;
    }

    this._resamplePos -= channel.length;
    return true;
  }
}

registerProcessor('pcm-16k-capture-processor', Pcm16kCaptureProcessor);
