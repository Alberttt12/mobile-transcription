export const RMS_DISPLAY_GAIN = 3.2;

/**
 * Stateful fractional area-averaging (boxcar) downsampler to 16kHz Int16 mono PCM.
 * Prevents high-frequency aliasing across arbitrary WebAudio render-quantum boundaries.
 */
export class BoxcarDownsampler16k {
  private readonly targetRate: number;
  private sampleAccum = 0;
  private phase = 0;

  constructor(targetRate = 16000) {
    this.targetRate = targetRate;
  }

  process(input: Float32Array, inputSampleRate: number): Int16Array {
    if (input.length === 0) {
      return new Int16Array(0);
    }

    if (inputSampleRate <= this.targetRate * 1.001) {
      const out = new Int16Array(input.length);
      for (let i = 0; i < input.length; i++) {
        const clamped = Math.max(-1, Math.min(1, input[i]));
        out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      return out;
    }

    const ratio = inputSampleRate / this.targetRate;
    const outSamples: number[] = [];

    for (let i = 0; i < input.length; i++) {
      const s = input[i];
      const nextPhase = this.phase + 1;
      if (nextPhase < ratio) {
        this.sampleAccum += s;
        this.phase = nextPhase;
      } else {
        const remain = ratio - this.phase;
        const avg = (this.sampleAccum + s * remain) / ratio;
        const clamped = Math.max(-1, Math.min(1, avg));
        outSamples.push(clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff);
        const carry = nextPhase - ratio;
        this.sampleAccum = s * carry;
        this.phase = carry;
      }
    }

    return Int16Array.from(outSamples);
  }

  reset(): void {
    this.sampleAccum = 0;
    this.phase = 0;
  }
}

/**
 * Downsamples Float32 mono audio from arbitrary hardware sampleRate (e.g. 48000 / 44100 Hz)
 * to 16000 Hz Int16 little-endian PCM and computes RMS audio level.
 */
export function downsampleTo16kInt16(
  inputBuffer: Float32Array,
  inputSampleRate: number,
  targetSampleRate = 16000
): { pcm16: Int16Array; rms: number } {
  if (inputBuffer.length === 0) {
    return { pcm16: new Int16Array(0), rms: 0 };
  }

  let sumSquares = 0;
  for (let i = 0; i < inputBuffer.length; i++) {
    const s = inputBuffer[i];
    sumSquares += s * s;
  }
  const rms = Math.min(1, Math.sqrt(sumSquares / inputBuffer.length) * RMS_DISPLAY_GAIN);

  if (inputSampleRate === targetSampleRate) {
    const pcm16 = new Int16Array(inputBuffer.length);
    for (let i = 0; i < inputBuffer.length; i++) {
      const clamped = Math.max(-1, Math.min(1, inputBuffer[i]));
      pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    }
    return { pcm16, rms };
  }

  const ratio = inputSampleRate / targetSampleRate;
  const outputLength = Math.max(1, Math.round(inputBuffer.length / ratio));
  const pcm16 = new Int16Array(outputLength);

  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < outputLength) {
    const nextOffsetBuffer = Math.min(
      inputBuffer.length,
      Math.round((offsetResult + 1) * ratio)
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += inputBuffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : inputBuffer[Math.min(offsetBuffer, inputBuffer.length - 1)];
    const clamped = Math.max(-1, Math.min(1, sample));
    pcm16[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return { pcm16, rms };
}

/**
 * Lightweight 1st-order high-pass filter (y[n] = alpha * (y[n-1] + x[n] - x[n-1]))
 * used for DC blocking (~20Hz) and speech-band energy estimation (~85Hz).
 */
export class HighPassFilter1P {
  private readonly cutoffHz: number;
  private prevInput = 0;
  private prevOutput = 0;

  constructor(cutoffHz = 85) {
    this.cutoffHz = cutoffHz;
  }

  processSample(sample: number, sampleRate: number): number {
    const alpha = 1 / (1 + (2 * Math.PI * this.cutoffHz) / sampleRate);
    const out = alpha * (this.prevOutput + sample - this.prevInput);
    this.prevInput = sample;
    this.prevOutput = out;
    return out;
  }

  reset(): void {
    this.prevInput = 0;
    this.prevOutput = 0;
  }
}

/**
 * Computes speech-band RMS after applying a 1st-order high-pass filter (default 85Hz)
 * so DC offset, wind, AC hum, and handling rumble do not inflate VAD energy.
 */
export function computeSpeechBandRms(
  samples: Float32Array,
  sampleRate: number,
  cutoffHz = 85
): number {
  if (samples.length === 0) return 0;
  const hp = new HighPassFilter1P(cutoffHz);
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const filtered = hp.processSample(samples[i], sampleRate);
    sumSq += filtered * filtered;
  }
  return Math.min(1, Math.sqrt(sumSq / samples.length) * RMS_DISPLAY_GAIN);
}

/**
 * 2nd-order Butterworth high-pass filter (Q = 1/sqrt(2), 12 dB/oct) implemented
 * in Direct Form II Transposed to remove DC offset and low-frequency train rumble.
 */
export class BiquadHighPassFilter {
  private readonly cutoffHz: number;
  private cachedSampleRate = 0;
  private b0 = 1;
  private b1 = 0;
  private b2 = 0;
  private a1 = 0;
  private a2 = 0;
  private z1 = 0;
  private z2 = 0;

  constructor(cutoffHz = 90) {
    this.cutoffHz = cutoffHz;
  }

  private updateCoefficients(sampleRate: number): void {
    const safeSr = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : 16000;
    if (safeSr === this.cachedSampleRate) return;
    this.cachedSampleRate = safeSr;

    const fc = Math.max(10, Math.min(safeSr * 0.45, this.cutoffHz));
    const w0 = (2 * Math.PI * fc) / safeSr;
    const cosW0 = Math.cos(w0);
    const sinW0 = Math.sin(w0);
    const alpha = sinW0 / Math.SQRT2;
    const a0 = 1 + alpha;

    this.b0 = ((1 + cosW0) / 2) / a0;
    this.b1 = -(1 + cosW0) / a0;
    this.b2 = ((1 + cosW0) / 2) / a0;
    this.a1 = (-2 * cosW0) / a0;
    this.a2 = (1 - alpha) / a0;
  }

  processSample(sample: number, sampleRate: number): number {
    if (!Number.isFinite(sample)) return 0;
    this.updateCoefficients(sampleRate);
    const y = this.b0 * sample + this.z1;
    this.z1 = this.b1 * sample - this.a1 * y + this.z2;
    this.z2 = this.b2 * sample - this.a2 * y;
    return y;
  }

  processBuffer(samples: Float32Array, sampleRate: number): Float32Array {
    if (samples.length === 0) return new Float32Array(0);
    this.updateCoefficients(sampleRate);
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      const x = samples[i];
      if (!Number.isFinite(x)) {
        out[i] = 0;
        continue;
      }
      const y = this.b0 * x + this.z1;
      this.z1 = this.b1 * x - this.a1 * y + this.z2;
      this.z2 = this.b2 * x - this.a2 * y;
      out[i] = y;
    }
    return out;
  }

  reset(): void {
    this.z1 = 0;
    this.z2 = 0;
  }
}

export interface QuietNormalizeOptions {
  minPeak?: number;
  quietCeiling?: number;
  targetPeak?: number;
  maxGain?: number;
}

/**
 * Softly normalizes quiet speech PCM chunks without amplifying pure silence or mutating inputs.
 */
export function normalizeQuietPcmChunks(
  chunks: Int16Array[],
  options?: QuietNormalizeOptions
): Int16Array[] {
  const minPeak = options?.minPeak ?? 600;
  const quietCeiling = options?.quietCeiling ?? 11000;
  const targetPeak = options?.targetPeak ?? 22000;
  const maxGain = options?.maxGain ?? 4.0;

  let peak = 0;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++) {
      const abs = Math.abs(chunk[i]);
      if (abs > peak) peak = abs;
    }
  }

  if (peak < minPeak || peak >= quietCeiling) {
    return chunks;
  }

  const gain = Math.min(maxGain, targetPeak / peak);
  return chunks.map((chunk) => {
    const out = new Int16Array(chunk.length);
    for (let i = 0; i < chunk.length; i++) {
      const scaled = Math.round(chunk[i] * gain);
      out[i] = scaled < -32768 ? -32768 : scaled > 32767 ? 32767 : scaled;
    }
    return out;
  });
}

export interface AdaptiveMicGainOptions {
  /** Capture profile mode: 'standard' passes through (hardware AGC), 'broadcast' runs smooth leveler (default: 'broadcast') */
  mode?: 'standard' | 'broadcast';
  /** Target gain-scaled RMS for normal speech after boost (default: 0.11) */
  targetSpeechRms?: number;
  /** Minimum raw RMS before leveling engages so pure digital silence stays unboosted (default: 0.004) */
  minSpeechRms?: number;
  /** Maximum adaptive gain factor (default: 4.0) */
  maxGain?: number;
  /** Maximum Int16 peak amplitude allowed after gain (default: 26000) */
  peakCeiling?: number;
}

/**
 * Smooth streaming microphone leveler for far-field / broadcast capture.
 * - In 'standard' mode, passes audio untouched so iOS/browser hardware AGC never fights software gain.
 * - In 'broadcast' mode, smoothly levels low-SNR distant speech using per-sample linear gain ramping
 *   (no 100ms step clicks or stationary-threshold pumping) with peak limiting to prevent clipping.
 */
export class AdaptiveMicGain {
  private readonly mode: 'standard' | 'broadcast';
  private readonly targetSpeechRms: number;
  private readonly minSpeechRms: number;
  private readonly maxGain: number;
  private readonly peakCeiling: number;

  private appliedGain = 1.0;

  constructor(options?: AdaptiveMicGainOptions) {
    this.mode = options?.mode ?? 'broadcast';
    this.targetSpeechRms = options?.targetSpeechRms ?? 0.11;
    this.minSpeechRms = options?.minSpeechRms ?? 0.004;
    this.maxGain = options?.maxGain ?? 4.0;
    this.peakCeiling = options?.peakCeiling ?? 26000;
  }

  process(
    pcm16: Int16Array,
    rawRms: number
  ): { pcm16: Int16Array; rms: number; gain: number } {
    const safeRms = Number.isFinite(rawRms) && rawRms > 0 ? rawRms : 0;

    if (this.mode === 'standard') {
      return { pcm16, rms: safeRms, gain: 1 };
    }

    if (pcm16.length === 0 || safeRms <= 0) {
      this.appliedGain = 1 + (this.appliedGain - 1) * 0.85;
      return { pcm16, rms: 0, gain: 1 };
    }

    let peak = 0;
    for (let i = 0; i < pcm16.length; i++) {
      const abs = Math.abs(pcm16[i]);
      if (abs > peak) peak = abs;
    }
    if (peak === 0) {
      this.appliedGain = 1 + (this.appliedGain - 1) * 0.85;
      return { pcm16, rms: 0, gain: 1 };
    }

    const maxSafeGain = Math.max(1, this.peakCeiling / peak);
    let endGain: number;

    if (safeRms < this.minSpeechRms) {
      // Pure digital/room silence: smoothly release toward unity gain
      endGain = Math.min(maxSafeGain, this.appliedGain + (1 - this.appliedGain) * 0.2);
    } else {
      const desiredGain = Math.max(
        1,
        Math.min(this.maxGain, this.targetSpeechRms / safeRms, maxSafeGain)
      );
      if (desiredGain >= this.appliedGain) {
        // Slow smooth boost to avoid pumping on ambient modulation
        endGain = Math.min(
          maxSafeGain,
          this.appliedGain + (desiredGain - this.appliedGain) * 0.25
        );
      } else {
        // Fast protective reduction on loud transients
        endGain = Math.min(
          maxSafeGain,
          this.appliedGain + (desiredGain - this.appliedGain) * 0.65
        );
      }
    }

    const startGain = this.appliedGain;
    if (startGain <= 1.01 && endGain <= 1.01) {
      this.appliedGain = 1;
      return { pcm16, rms: safeRms, gain: 1 };
    }

    const boosted = new Int16Array(pcm16.length);
    const sampleLimit = peak <= this.peakCeiling ? this.peakCeiling : 32767;
    if (endGain < startGain) {
      const rampLen = Math.min(pcm16.length, 64);
      const rampStep = rampLen > 1 ? (endGain - startGain) / (rampLen - 1) : 0;
      for (let i = 0; i < pcm16.length; i++) {
        const g = i < rampLen ? startGain + rampStep * i : endGain;
        const scaled = Math.round(pcm16[i] * g);
        boosted[i] =
          scaled < -sampleLimit
            ? -sampleLimit
            : scaled > sampleLimit
            ? sampleLimit
            : scaled;
      }
    } else {
      const rampDenom = pcm16.length > 1 ? pcm16.length - 1 : 1;
      const gainDelta = endGain - startGain;
      for (let i = 0; i < pcm16.length; i++) {
        const g = startGain + (gainDelta * i) / rampDenom;
        const scaled = Math.round(pcm16[i] * g);
        boosted[i] =
          scaled < -32768 ? -32768 : scaled > 32767 ? 32767 : scaled;
      }
    }

    this.appliedGain = endGain;
    const avgGain = endGain < startGain ? endGain : (startGain + endGain) * 0.5;
    return {
      pcm16: boosted,
      rms: Math.min(1, safeRms * avgGain),
      gain: endGain,
    };
  }

  reset(): void {
    this.appliedGain = 1.0;
  }
}

/**
 * Encodes Int16Array buffer (little-endian) to Base64 string for Gemini Live API audio/pcm;rate=16000.
 */
export function int16ToBase64(pcm16: Int16Array): string {
  const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
  let binary = '';
  const chunkSize = 0x2000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

/**
 * Formats elapsed milliseconds into [MM:SS] or [HH:MM:SS] timestamp string.
 */
export function formatElapsedTimestamp(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  const mm = String(minutes).padStart(2, '0');
  const ss = String(seconds).padStart(2, '0');
  if (hours > 0) {
    const hh = String(hours).padStart(2, '0');
    return `${hh}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

/**
 * Maps linear (gain-scaled) RMS to a perceptual dB-based meter level in [0, 1].
 * Quiet room noise (<= -38 dB, RMS <= ~0.0126) maps cleanly to 0; loud speech
 * (-4 dB, RMS >= ~0.63) saturates at 1.
 */
export function normalizeAudioRmsForMeter(audioRms: number): number {
  if (!Number.isFinite(audioRms) || audioRms <= 0.0126) {
    return 0;
  }
  const db = 20 * Math.log10(Math.min(1, audioRms));
  return Math.max(0, Math.min(1, (db + 38) / 34));
}

/**
 * Determines whether a new RMS sample produces a perceptible meter change worth re-rendering.
 * Guarantees a render when dropping back to the silence floor so bars never stick non-zero.
 */
export function shouldRenderAudioRmsChange(
  prevRms: number,
  nextRms: number,
  minMeterDelta = 0.03
): boolean {
  const prevLevel = normalizeAudioRmsForMeter(prevRms);
  const nextLevel = normalizeAudioRmsForMeter(nextRms);
  if (prevLevel === 0 && nextLevel === 0) return false;
  if (nextLevel === 0) return true;
  return Math.abs(nextLevel - prevLevel) >= minMeterDelta;
}

