import type { AudioCaptureProfile } from '../types/recording';
import {
  AdaptiveMicGain,
  BiquadHighPassFilter,
  BoxcarDownsampler16k,
  RMS_DISPLAY_GAIN,
  int16ToBase64,
  normalizeQuietPcmChunks,
} from '../utils/pcmUtils';
import { logAudioCapture } from './debugLogger';

export interface PcmChunkEvent {
  readonly base64Pcm: string;
  rms: number;
  pcm16: Int16Array;
}

export interface AudioInterruptionEvent {
  kind: 'interrupted' | 'resumed' | 'track-ended';
  message: string;
}

export interface AudioCaptureProfileConfig {
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
  highPassCutoffHz: number;
  useSoftwareLeveler: boolean;
}

export function getAudioCaptureProfileConfig(
  profile: AudioCaptureProfile
): AudioCaptureProfileConfig {
  if (profile === 'broadcast') {
    return {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      highPassCutoffHz: 130,
      useSoftwareLeveler: true,
    };
  }
  return {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    highPassCutoffHz: 90,
    useSoftwareLeveler: false,
  };
}

export interface AudioCaptureStartOptions {
  onInterruption?: (event: AudioInterruptionEvent) => void;
  captureProfile?: AudioCaptureProfile;
}

export function createLazyPcmChunk(pcm16: Int16Array, rms: number): PcmChunkEvent {
  let cachedBase64: string | null = null;
  return {
    pcm16,
    rms,
    get base64Pcm(): string {
      if (cachedBase64 === null) {
        cachedBase64 = int16ToBase64(pcm16);
      }
      return cachedBase64;
    },
  };
}

const INLINE_WORKLET_CODE = `
class Pcm16kCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this._targetRate = 16000;
    this._chunkSamples = 1600; // 100ms at 16kHz
    this._outBuffer = new Int16Array(this._chunkSamples);
    this._outIndex = 0;
    this._sampleAccum = 0;
    this._phase = 0;
    this._rmsAccum = 0;
    this._rmsCount = 0;
    const sr = typeof sampleRate === 'number' && sampleRate > 0 ? sampleRate : 16000;
    const rawFc = options && options.processorOptions && typeof options.processorOptions.highPassCutoffHz === 'number'
      ? options.processorOptions.highPassCutoffHz
      : 90;
    const fc = Math.max(10, Math.min(sr * 0.45, rawFc));
    const w0 = (2 * Math.PI * fc) / sr;
    const cosW0 = Math.cos(w0);
    const sinW0 = Math.sin(w0);
    const alpha = sinW0 / Math.SQRT2;
    const a0 = 1 + alpha;
    this._b0 = ((1 + cosW0) / 2) / a0;
    this._b1 = -(1 + cosW0) / a0;
    this._b2 = ((1 + cosW0) / 2) / a0;
    this._a1 = (-2 * cosW0) / a0;
    this._a2 = (1 - alpha) / a0;
    this._z1 = 0;
    this._z2 = 0;
  }

  _pushSample(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    this._outBuffer[this._outIndex++] =
      clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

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
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / this._targetRate;

    for (let i = 0; i < channel.length; i++) {
      const raw = channel[i];
      if (!Number.isFinite(raw)) continue;

      // 2nd-order Butterworth high-pass filter (Direct Form II Transposed)
      // applied to BOTH output PCM and RMS energy to eliminate low-frequency rumble.
      const filtered = this._b0 * raw + this._z1;
      this._z1 = this._b1 * raw - this._a1 * filtered + this._z2;
      this._z2 = this._b2 * raw - this._a2 * filtered;

      this._rmsAccum += filtered * filtered;
      this._rmsCount++;

      if (ratio <= 1.001) {
        this._pushSample(filtered);
        continue;
      }

      const nextPhase = this._phase + 1;
      if (nextPhase < ratio) {
        this._sampleAccum += filtered;
        this._phase = nextPhase;
      } else {
        const remain = ratio - this._phase;
        const avg = (this._sampleAccum + filtered * remain) / ratio;
        this._pushSample(avg);
        const carry = nextPhase - ratio;
        this._sampleAccum = filtered * carry;
        this._phase = carry;
      }
    }

    return true;
  }
}
registerProcessor('pcm-16k-capture-processor', Pcm16kCaptureProcessor);
`;

/**
 * Encodes an array of 16kHz Int16 mono PCM chunks into a standard RIFF WAV Base64 string.
 * Used purely in-memory as an ultra-fast fallback for very short clips if Live VAD didn't flush.
 */
export function encodePcmChunksToWavBase64(
  chunks: Int16Array[],
  sampleRate = 16000,
  options?: { normalizeQuiet?: boolean }
): string {
  const effectiveChunks = options?.normalizeQuiet
    ? normalizeQuietPcmChunks(chunks)
    : chunks;
  const totalSamples = effectiveChunks.reduce((acc, c) => acc + c.length, 0);
  const dataByteLength = totalSamples * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // AudioFormat = 1 (PCM)
  view.setUint16(22, 1, true); // NumChannels = 1 (Mono)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // ByteRate
  view.setUint16(32, 2, true); // BlockAlign
  view.setUint16(34, 16, true); // BitsPerSample
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);

  let sampleOffset = 0;
  const pcmOut = new Int16Array(buffer, 44, totalSamples);
  for (const chunk of effectiveChunks) {
    pcmOut.set(chunk, sampleOffset);
    sampleOffset += chunk.length;
  }

  const bytes = new Uint8Array(buffer);
  let binary = '';
  const step = 0x2000;
  for (let i = 0; i < bytes.length; i += step) {
    binary += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(binary);
}

/**
 * Bounded FIFO ring buffer that holds 100ms PCM chunks captured from T=0ms
 * while the Gemini Live WebSocket handshake (~200-400ms) completes setupComplete.
 * Prevents clipping the speaker's opening syllable.
 */
export class PreConnectRingBuffer<T> {
  private queue: T[] = [];
  private isReady = false;
  private readonly maxItems: number;
  private consumer: ((item: T) => void) | null = null;

  constructor(maxItems = 60) {
    this.maxItems = maxItems;
  }

  push(item: T): void {
    if (this.isReady && this.consumer) {
      this.consumer(item);
      return;
    }
    if (this.queue.length >= this.maxItems) {
      this.queue.shift();
    }
    this.queue.push(item);
  }

  attachConsumerAndFlush(consumer: (item: T) => void): void {
    this.consumer = consumer;
    this.isReady = true;
    while (this.queue.length > 0) {
      const next = this.queue.shift();
      if (next !== undefined) {
        consumer(next);
      }
    }
  }

  pauseToBuffer(): void {
    this.isReady = false;
  }

  clear(): void {
    this.queue = [];
    this.isReady = false;
    this.consumer = null;
  }

  get bufferedCount(): number {
    return this.queue.length;
  }
}

// Keep at most 45 seconds (450 x 100ms chunks = ~1.4 MB in RAM, zero disk) as an instant short-clip fallback
const MAX_FALLBACK_PCM_CHUNKS = 450;

export class MobileAudioCapture {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private fallbackNode: ScriptProcessorNode | null = null;
  private silentGainNode: GainNode | null = null;
  private wakeLock: WakeLockSentinel | null = null;
  private isCapturing = false;
  private aborted = false;
  private wasInterrupted = false;
  private onWakeLockChange?: (locked: boolean) => void;
  private onInterruption?: (event: AudioInterruptionEvent) => void;
  private trackEndedCleanups: Array<() => void> = [];
  private audioCtxStateCleanup: (() => void) | null = null;

  private recentPcmChunks: Int16Array[] = [];
  private peakRms = 0;
  private fallbackBufferingEnabled = true;
  private isPaused = false;
  private micGain = new AdaptiveMicGain({ mode: 'standard' });
  private fallbackHpf: BiquadHighPassFilter | null = null;
  private fallbackDownsampler: BoxcarDownsampler16k | null = null;
  private telemetryFrames = 0;

  private readonly handleVisibilityChange = async () => {
    if (
      document.visibilityState !== 'visible' ||
      this.aborted ||
      !this.isCapturing ||
      this.isPaused
    ) {
      return;
    }

    if (!this.wakeLock) {
      await this.acquireWakeLock();
    }

    const ctx = this.audioCtx;
    if (ctx && (ctx.state as string) !== 'running') {
      try {
        await ctx.resume();
      } catch {
        // State check below handles failure
      }
      if (this.aborted || !this.isCapturing) return;
      if ((ctx.state as string) === 'running') {
        if (this.wasInterrupted) {
          this.wasInterrupted = false;
          this.onInterruption?.({ kind: 'resumed', message: '' });
        }
      } else {
        this.wasInterrupted = true;
        this.onInterruption?.({
          kind: 'interrupted',
          message: '無法自動恢復麥克風，請停止後重新開始錄音。',
        });
      }
    }
  };

  async start(
    onChunk: (chunk: PcmChunkEvent) => void,
    onWakeLockChange?: (locked: boolean) => void,
    options?: AudioCaptureStartOptions
  ): Promise<void> {
    this.aborted = false;
    this.wasInterrupted = false;
    this.isPaused = false;
    this.onWakeLockChange = onWakeLockChange;
    this.onInterruption = options?.onInterruption;
    const profile: AudioCaptureProfile = options?.captureProfile ?? 'standard';
    const profileConfig = getAudioCaptureProfileConfig(profile);
    this.recentPcmChunks = [];
    this.peakRms = 0;
    this.fallbackBufferingEnabled = true;
    this.telemetryFrames = 0;
    this.micGain = new AdaptiveMicGain({ mode: profile });
    this.micGain.reset();
    this.fallbackHpf = null;
    this.fallbackDownsampler = null;

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('目前瀏覽器不支援麥克風錄音（請確認使用 HTTPS 網址開啟）。');
    }

    // Unlock AudioContext synchronously during the user's tap gesture (critical for iOS Safari!)
    // Prefer native 16kHz AudioContext so the browser performs anti-aliased hardware resampling.
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    let audioCtx: AudioContext;
    try {
      audioCtx = new AudioCtx({ sampleRate: 16000 });
    } catch {
      audioCtx = new AudioCtx();
    }
    this.audioCtx = audioCtx;
    if (audioCtx.state === 'suspended') {
      void audioCtx.resume().catch(() => {});
    }

    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: profileConfig.echoCancellation,
          noiseSuppression: profileConfig.noiseSuppression,
          autoGainControl: profileConfig.autoGainControl,
        },
      });
    } catch (err) {
      await audioCtx.close().catch(() => {});
      if (this.audioCtx === audioCtx) {
        this.audioCtx = null;
      }
      throw err;
    }

    if (this.aborted) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      await this.stop();
      return;
    }

    this.stream = stream;

    if (audioCtx.state !== 'running') {
      await audioCtx.resume().catch(() => {});
    }
    if (this.aborted) {
      await this.stop();
      return;
    }

    if (typeof audioCtx.addEventListener === 'function') {
      const handleStateChange = () => {
        if (!this.isCapturing || this.aborted || this.isPaused) return;
        const state = audioCtx.state as string;
        if (state === 'suspended' || state === 'interrupted') {
          this.wasInterrupted = true;
          this.onInterruption?.({
            kind: 'interrupted',
            message: '系統暫停了麥克風收音（可能因來電或切換 App），返回後將自動恢復⋯',
          });
        } else if (state === 'running' && this.wasInterrupted) {
          this.wasInterrupted = false;
          this.onInterruption?.({ kind: 'resumed', message: '' });
        }
      };
      audioCtx.addEventListener('statechange', handleStateChange);
      this.audioCtxStateCleanup = () => {
        audioCtx.removeEventListener('statechange', handleStateChange);
      };
    }

    this.trackEndedCleanups = [];
    for (const track of stream.getTracks()) {
      if (typeof track.addEventListener === 'function') {
        const handleTrackEnded = () => {
          if (!this.isCapturing || this.aborted) return;
          this.onInterruption?.({
            kind: 'track-ended',
            message:
              '麥克風裝置已中斷（例如藍牙耳機斷線或系統回收權限），請停止並重新開始錄音。',
          });
        };
        track.addEventListener('ended', handleTrackEnded);
        this.trackEndedCleanups.push(() => {
          track.removeEventListener('ended', handleTrackEnded);
        });
      }
    }

    this.sourceNode = audioCtx.createMediaStreamSource(stream);
    // Connect processing nodes through a 0-gain sink to destination so WebKit / iOS Safari actively pulls audio frames!
    this.silentGainNode = audioCtx.createGain();
    this.silentGainNode.gain.value = 0;
    this.silentGainNode.connect(audioCtx.destination);

    const recordPcmFrame = (pcm16: Int16Array, rms: number) => {
      if (!this.isCapturing || this.aborted || this.isPaused || pcm16.length === 0) return;
      const safeRms = Number.isFinite(rms) && rms > 0 ? rms : 0;
      const { pcm16: effectivePcm, rms: effectiveRms, gain } = this.micGain.process(
        pcm16,
        safeRms
      );
      if (this.fallbackBufferingEnabled) {
        if (effectiveRms > this.peakRms) {
          this.peakRms = effectiveRms;
        }
        if (this.recentPcmChunks.length >= MAX_FALLBACK_PCM_CHUNKS) {
          this.recentPcmChunks.shift();
        }
        this.recentPcmChunks.push(effectivePcm);
      }
      this.telemetryFrames++;
      if (this.telemetryFrames % 20 === 0) {
        let peak = 0;
        for (let i = 0; i < effectivePcm.length; i++) {
          const abs = Math.abs(effectivePcm[i]);
          if (abs > peak) peak = abs;
        }
        const rawDb =
          safeRms > 0 ? (20 * Math.log10(safeRms)).toFixed(1) : '-inf';
        const outDb =
          effectiveRms > 0 ? (20 * Math.log10(effectiveRms)).toFixed(1) : '-inf';
        logAudioCapture('telemetry', {
          profile,
          rawDb,
          outDb,
          gain: gain.toFixed(2),
          peak,
        });
      }
      onChunk(createLazyPcmChunk(effectivePcm, effectiveRms));
    };

    // Load AudioWorklet via inline Blob URL (0 network latency, immune to subpath/SW caching quirks)
    let workletLoaded = false;
    if (audioCtx.audioWorklet) {
      let blobUrl: string | null = null;
      try {
        const blob = new Blob([INLINE_WORKLET_CODE], {
          type: 'application/javascript',
        });
        blobUrl = URL.createObjectURL(blob);
        await audioCtx.audioWorklet.addModule(blobUrl);
        if (this.aborted) {
          await this.stop();
          return;
        }
        this.workletNode = new AudioWorkletNode(
          audioCtx,
          'pcm-16k-capture-processor',
          {
            processorOptions: {
              highPassCutoffHz: profileConfig.highPassCutoffHz,
            },
          }
        );
        this.workletNode.port.onmessage = (
          ev: MessageEvent<{ pcmBuffer: ArrayBuffer; rms: number }>
        ) => {
          recordPcmFrame(new Int16Array(ev.data.pcmBuffer), ev.data.rms);
        };
        workletLoaded = true;
      } catch {
        workletLoaded = false;
      } finally {
        if (blobUrl) {
          URL.revokeObjectURL(blobUrl);
        }
      }
    }

    if (this.aborted) {
      await this.stop();
      return;
    }

    this.isCapturing = true;

    if (workletLoaded && this.workletNode && this.sourceNode && this.silentGainNode) {
      this.sourceNode.connect(this.workletNode);
      this.workletNode.connect(this.silentGainNode);
    } else if (this.sourceNode && this.silentGainNode) {
      const sampleRate = audioCtx.sampleRate;
      const hpf = new BiquadHighPassFilter(profileConfig.highPassCutoffHz);
      const downsampler = new BoxcarDownsampler16k(16000);
      this.fallbackHpf = hpf;
      this.fallbackDownsampler = downsampler;
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (e: AudioProcessingEvent) => {
        if (!this.isCapturing || this.aborted) return;
        const input = e.inputBuffer.getChannelData(0);
        const filtered = hpf.processBuffer(input, sampleRate);
        let sumSq = 0;
        for (let i = 0; i < filtered.length; i++) {
          const s = filtered[i];
          sumSq += s * s;
        }
        const rms =
          filtered.length > 0
            ? Math.min(1, Math.sqrt(sumSq / filtered.length) * RMS_DISPLAY_GAIN)
            : 0;
        const pcm16 = downsampler.process(filtered, sampleRate);
        recordPcmFrame(pcm16, rms);
      };
      this.sourceNode.connect(processor);
      processor.connect(this.silentGainNode);
      this.fallbackNode = processor;
    }

    const firstTrack = stream.getTracks()[0];
    const trackSettings =
      firstTrack && typeof firstTrack.getSettings === 'function'
        ? firstTrack.getSettings()
        : undefined;
    logAudioCapture('start', {
      profile,
      hpfHz: profileConfig.highPassCutoffHz,
      engine: workletLoaded ? 'worklet' : 'scriptProcessor',
      ctxRate: audioCtx.sampleRate,
      reqEc: profileConfig.echoCancellation,
      reqNs: profileConfig.noiseSuppression,
      reqAgc: profileConfig.autoGainControl,
      actEc: trackSettings?.echoCancellation,
      actNs: trackSettings?.noiseSuppression,
      actAgc: trackSettings?.autoGainControl,
      actRate: trackSettings?.sampleRate,
    });

    await this.acquireWakeLock();
    if (this.aborted) {
      await this.stop();
      return;
    }
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
  }

  /**
   * Returns true if the microphone captured audible speech energy above ambient floor.
   */
  hasAudibleSignal(): boolean {
    return this.recentPcmChunks.length > 0 && this.peakRms > 0.014;
  }

  /**
   * Exports the bounded in-memory PCM buffer as a Base64 WAV string for instant fallback transcription,
   * without writing anything to disk.
   */
  exportFallbackWavBase64(): string | null {
    if (!this.hasAudibleSignal()) return null;
    return encodePcmChunksToWavBase64(this.recentPcmChunks, 16000, {
      normalizeQuiet: true,
    });
  }

  clearFallbackBuffer(): void {
    this.recentPcmChunks = [];
    this.peakRms = 0;
  }

  /**
   * Stops retaining PCM chunks for short-clip fallback and releases buffered audio immediately.
   */
  disableFallbackBuffering(): void {
    this.fallbackBufferingEnabled = false;
    this.clearFallbackBuffer();
  }

  /**
   * Temporarily suspends microphone capture and AudioContext without closing the live pipeline.
   */
  async pause(): Promise<void> {
    if (!this.isCapturing || this.aborted || this.isPaused) return;
    this.isPaused = true;
    this.wasInterrupted = false;
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.enabled = false;
      }
    }
    if (this.audioCtx && typeof this.audioCtx.suspend === 'function') {
      await this.audioCtx.suspend().catch(() => {});
    }
  }

  /**
   * Resumes microphone capture and AudioContext after a manual pause.
   */
  async resume(): Promise<void> {
    if (!this.isCapturing || this.aborted || !this.isPaused) return;
    this.micGain.reset();
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.enabled = true;
      }
    }
    if (this.audioCtx && typeof this.audioCtx.resume === 'function') {
      await this.audioCtx.resume().catch(() => {});
    }
    this.isPaused = false;
    if (!this.wakeLock) {
      await this.acquireWakeLock();
    }
  }

  private async acquireWakeLock(): Promise<void> {
    try {
      if ('wakeLock' in navigator && navigator.wakeLock) {
        const sentinel = await navigator.wakeLock.request('screen');
        if (this.aborted || !this.isCapturing) {
          await sentinel.release().catch(() => {});
          return;
        }
        this.wakeLock = sentinel;
        this.onWakeLockChange?.(true);
        sentinel.addEventListener('release', () => {
          if (this.wakeLock === sentinel) {
            this.wakeLock = null;
            this.onWakeLockChange?.(false);
          }
        });
      }
    } catch {
      if (!this.aborted) {
        this.onWakeLockChange?.(false);
      }
    }
  }

  async stop(): Promise<void> {
    this.aborted = true;
    this.isCapturing = false;
    this.isPaused = false;
    this.wasInterrupted = false;
    this.telemetryFrames = 0;
    this.micGain.reset();
    this.fallbackHpf?.reset();
    this.fallbackHpf = null;
    this.fallbackDownsampler?.reset();
    this.fallbackDownsampler = null;
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);

    if (this.audioCtxStateCleanup) {
      this.audioCtxStateCleanup();
      this.audioCtxStateCleanup = null;
    }
    if (this.trackEndedCleanups.length > 0) {
      for (const cleanup of this.trackEndedCleanups) {
        cleanup();
      }
      this.trackEndedCleanups = [];
    }

    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }

    if (this.fallbackNode) {
      this.fallbackNode.onaudioprocess = null;
      this.fallbackNode.disconnect();
      this.fallbackNode = null;
    }

    if (this.silentGainNode) {
      this.silentGainNode.disconnect();
      this.silentGainNode = null;
    }

    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }

    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }

    if (this.audioCtx) {
      try {
        await this.audioCtx.close();
      } catch {
        // Ignore already-closed AudioContext
      }
      this.audioCtx = null;
    }

    if (this.wakeLock) {
      try {
        await this.wakeLock.release();
      } catch {
        // Ignore release error
      }
      this.wakeLock = null;
      this.onWakeLockChange?.(false);
    }
  }
}
