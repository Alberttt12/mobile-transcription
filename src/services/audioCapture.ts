import { downsampleTo16kInt16, int16ToBase64 } from '../utils/pcmUtils';

export interface PcmChunkEvent {
  base64Pcm: string;
  rms: number;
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

export class MobileAudioCapture {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private fallbackNode: ScriptProcessorNode | null = null;
  private wakeLock: WakeLockSentinel | null = null;
  private isCapturing = false;
  private onWakeLockChange?: (locked: boolean) => void;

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
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('目前瀏覽器不支援麥克風錄音（請確認使用 HTTPS 網址開啟）。');
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new AudioCtx();
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
    this.isCapturing = true;

    await this.acquireWakeLock();
    document.addEventListener('visibilitychange', this.handleVisibilityChange);

    // Prefer dedicated AudioWorklet thread; gracefully fallback to ScriptProcessorNode if needed
    let workletLoaded = false;
    if (this.audioCtx.audioWorklet) {
      try {
        await this.audioCtx.audioWorklet.addModule('./pcm-processor.worklet.js');
        this.workletNode = new AudioWorkletNode(
          this.audioCtx,
          'pcm-16k-capture-processor'
        );
        this.workletNode.port.onmessage = (
          ev: MessageEvent<{ pcmBuffer: ArrayBuffer; rms: number }>
        ) => {
          if (!this.isCapturing) return;
          const pcm16 = new Int16Array(ev.data.pcmBuffer);
          onChunk({
            base64Pcm: int16ToBase64(pcm16),
            rms: ev.data.rms,
          });
        };
        this.sourceNode.connect(this.workletNode);
        workletLoaded = true;
      } catch {
        workletLoaded = false;
      }
    }

    if (!workletLoaded && this.audioCtx) {
      const sampleRate = this.audioCtx.sampleRate;
      const processor = this.audioCtx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (e: AudioProcessingEvent) => {
        if (!this.isCapturing) return;
        const input = e.inputBuffer.getChannelData(0);
        const { pcm16, rms } = downsampleTo16kInt16(input, sampleRate, 16000);
        if (pcm16.length > 0) {
          onChunk({
            base64Pcm: int16ToBase64(pcm16),
            rms,
          });
        }
      };
      // Connect to a silent gain node so ScriptProcessor ticks without speaker feedback
      const silentGain = this.audioCtx.createGain();
      silentGain.gain.value = 0;
      this.sourceNode.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(this.audioCtx.destination);
      this.fallbackNode = processor;
    }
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
