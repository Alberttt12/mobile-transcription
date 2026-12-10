import { downsampleTo16kInt16, int16ToBase64 } from '../utils/pcmUtils';

export interface PcmChunkEvent {
  base64Pcm: string;
  rms: number;
  pcm16: Int16Array;
}

const INLINE_WORKLET_CODE = `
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
            ? Math.min(1, Math.sqrt(this._rmsAccum / this._rmsCount) * 3.5)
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
`;

/**
 * Encodes an array of 16kHz Int16 mono PCM chunks into a standard RIFF WAV Base64 string.
 * Used purely in-memory as an ultra-fast fallback for very short clips if Live VAD didn't flush.
 */
export function encodePcmChunksToWavBase64(chunks: Int16Array[], sampleRate = 16000): string {
  const totalSamples = chunks.reduce((acc, c) => acc + c.length, 0);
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
  for (const chunk of chunks) {
    pcmOut.set(chunk, sampleOffset);
    sampleOffset += chunk.length;
  }

  const bytes = new Uint8Array(buffer);
  let binary = '';
  const step = 0x8000;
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
  private onWakeLockChange?: (locked: boolean) => void;

  private recentPcmChunks: Int16Array[] = [];
  private peakRms = 0;

  private readonly handleVisibilityChange = async () => {
    if (document.visibilityState === 'visible' && this.isCapturing && !this.wakeLock) {
      await this.acquireWakeLock();
    }
  };

  async start(
    onChunk: (chunk: PcmChunkEvent) => void,
    onWakeLockChange?: (locked: boolean) => void
  ): Promise<void> {
    this.onWakeLockChange = onWakeLockChange;
    this.recentPcmChunks = [];
    this.peakRms = 0;

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('目前瀏覽器不支援麥克風錄音（請確認使用 HTTPS 網址開啟）。');
    }

    // Unlock AudioContext synchronously during the user's tap gesture (critical for iOS Safari!)
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new AudioCtx();
    if (this.audioCtx.state === 'suspended') {
      void this.audioCtx.resume();
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      await this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
      throw err;
    }

    if (this.audioCtx.state !== 'running') {
      await this.audioCtx.resume();
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
    // Connect processing nodes through a 0-gain sink to destination so WebKit / iOS Safari actively pulls audio frames!
    this.silentGainNode = this.audioCtx.createGain();
    this.silentGainNode.gain.value = 0;
    this.silentGainNode.connect(this.audioCtx.destination);
    this.isCapturing = true;

    const recordPcmFrame = (pcm16: Int16Array, rms: number) => {
      if (!this.isCapturing || pcm16.length === 0) return;
      if (rms > this.peakRms) {
        this.peakRms = rms;
      }
      if (this.recentPcmChunks.length >= MAX_FALLBACK_PCM_CHUNKS) {
        this.recentPcmChunks.shift();
      }
      this.recentPcmChunks.push(pcm16);
      onChunk({
        base64Pcm: int16ToBase64(pcm16),
        rms,
        pcm16,
      });
    };

    await this.acquireWakeLock();
    document.addEventListener('visibilitychange', this.handleVisibilityChange);

    // Load AudioWorklet via inline Blob URL (0 network latency, immune to subpath/SW caching quirks)
    let workletLoaded = false;
    if (this.audioCtx.audioWorklet) {
      let blobUrl: string | null = null;
      try {
        const blob = new Blob([INLINE_WORKLET_CODE], {
          type: 'application/javascript',
        });
        blobUrl = URL.createObjectURL(blob);
        await this.audioCtx.audioWorklet.addModule(blobUrl);
        this.workletNode = new AudioWorkletNode(
          this.audioCtx,
          'pcm-16k-capture-processor'
        );
        this.workletNode.port.onmessage = (
          ev: MessageEvent<{ pcmBuffer: ArrayBuffer; rms: number }>
        ) => {
          recordPcmFrame(new Int16Array(ev.data.pcmBuffer), ev.data.rms);
        };
        this.sourceNode.connect(this.workletNode);
        this.workletNode.connect(this.silentGainNode);
        workletLoaded = true;
      } catch {
        workletLoaded = false;
      } finally {
        if (blobUrl) {
          URL.revokeObjectURL(blobUrl);
        }
      }
    }

    if (!workletLoaded && this.audioCtx && this.silentGainNode) {
      const sampleRate = this.audioCtx.sampleRate;
      const processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (e: AudioProcessingEvent) => {
        if (!this.isCapturing) return;
        const input = e.inputBuffer.getChannelData(0);
        const { pcm16, rms } = downsampleTo16kInt16(input, sampleRate, 16000);
        recordPcmFrame(pcm16, rms);
      };
      this.sourceNode.connect(processor);
      processor.connect(this.silentGainNode);
      this.fallbackNode = processor;
    }
  }

  /**
   * Returns true if the microphone captured audible speech energy above ambient floor.
   */
  hasAudibleSignal(): boolean {
    return this.recentPcmChunks.length > 0 && this.peakRms > 0.025;
  }

  /**
   * Exports the bounded in-memory PCM buffer as a Base64 WAV string for instant fallback transcription,
   * without writing anything to disk.
   */
  exportFallbackWavBase64(): string | null {
    if (!this.hasAudibleSignal()) return null;
    return encodePcmChunksToWavBase64(this.recentPcmChunks, 16000);
  }

  clearFallbackBuffer(): void {
    this.recentPcmChunks = [];
    this.peakRms = 0;
  }

  private async acquireWakeLock(): Promise<void> {
    try {
      if ('wakeLock' in navigator && navigator.wakeLock) {
        this.wakeLock = await navigator.wakeLock.request('screen');
        this.onWakeLockChange?.(true);
        this.wakeLock.addEventListener('release', () => {
          this.wakeLock = null;
          this.onWakeLockChange?.(false);
        });
      }
    } catch {
      this.onWakeLockChange?.(false);
    }
  }

  async stop(): Promise<void> {
    this.isCapturing = false;
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);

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
