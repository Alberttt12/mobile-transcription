import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { MobileAudioCapture } from '../services/audioCapture';
import {
  streamFollowUpAnswer,
  streamStructuredSummary,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import type { TranscriptSegment } from '../types/recording';

function makeSeg(id = 's1', verbatimText = 'Hello world.'): TranscriptSegment {
  return {
    id,
    timestampMs: 0,
    formattedTime: '00:00',
    verbatimText,
    translatedText: '你好世界。',
    translationStatus: 'done',
  };
}

describe('Wave 1: High-Noise Adaptive VAD Anti-Lock-On', () => {
  it('LiveVadStreamGate adapts upward to sustained 0.032 office noise, unlocks, detects 0.22 speech, and recovers on quiet', () => {
    let pauses = 0;
    const gate = new LiveVadStreamGate({
      onForwardChunk: () => {},
      onSilencePause: () => {
        pauses++;
      },
    });

    // Start speaking with loud voice
    for (let i = 0; i < 5; i++) {
      gate.processChunk({ base64Pcm: 'voice', rms: 0.22 });
    }
    expect(gate.getStats().isSpeaking).toBe(true);

    // Sustained moderate office / AC floor (rms = 0.032) adapts upward and unlocks
    for (let i = 0; i < 320; i++) {
      gate.processChunk({ base64Pcm: 'noise', rms: 0.032 });
    }
    expect(pauses).toBeGreaterThanOrEqual(1);
    expect(gate.getStats().isSpeaking).toBe(false);

    // Clear speech above elevated threshold must immediately re-trigger speaking
    gate.processChunk({ base64Pcm: 'speech-resume', rms: 0.22 });
    expect(gate.getStats().isSpeaking).toBe(true);

    // Pause in the noisy environment unlocks again
    for (let i = 0; i < 20; i++) {
      gate.processChunk({ base64Pcm: 'noise-tail', rms: 0.032 });
    }
    expect(gate.getStats().isSpeaking).toBe(false);

    // Return to quiet room (rms = 0.006): threshold must drop back down so quiet speech (0.04) triggers again
    for (let i = 0; i < 80; i++) {
      gate.processChunk({ base64Pcm: 'quiet', rms: 0.006 });
    }
    gate.processChunk({ base64Pcm: 'soft-speech', rms: 0.04 });
    expect(gate.getStats().isSpeaking).toBe(true);
  });

  it('EcoVadSegmenter adapts upward to sustained 0.032 office noise, cuts utterance, and recovers threshold on quiet', () => {
    const emitted: Array<{ durationMs: number }> = [];
    const chunk = new Int16Array(1600).fill(500);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push({ durationMs: u.durationMs }),
    });

    let t = 0;
    for (let i = 0; i < 5; i++) {
      t += 100;
      segmenter.processChunk({ pcm16: chunk, rms: 0.22 }, t);
    }
    expect(segmenter.getStats().isSpeaking).toBe(true);

    for (let i = 0; i < 320; i++) {
      t += 100;
      segmenter.processChunk({ pcm16: chunk, rms: 0.032 }, t);
    }
    expect(emitted.length).toBeGreaterThanOrEqual(1);
    expect(segmenter.getStats().isSpeaking).toBe(false);

    // Loud speech in noise resumes capturing
    t += 100;
    segmenter.processChunk({ pcm16: chunk, rms: 0.22 }, t);
    expect(segmenter.getStats().isSpeaking).toBe(true);

    // Pause in noise cuts cleanly
    for (let i = 0; i < 20; i++) {
      t += 100;
      segmenter.processChunk({ pcm16: chunk, rms: 0.032 }, t);
    }
    expect(segmenter.getStats().isSpeaking).toBe(false);

    // Return to quiet floor: softer voice (0.04) should trigger again
    for (let i = 0; i < 80; i++) {
      t += 100;
      segmenter.processChunk({ pcm16: chunk, rms: 0.006 }, t);
    }
    t += 100;
    segmenter.processChunk({ pcm16: chunk, rms: 0.04 }, t);
    expect(segmenter.getStats().isSpeaking).toBe(true);
  });
});

describe('Wave 1: Live Hot-Swap & Reconnect Timestamp Preservation', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  function createMockLiveClient(callbacksList: LiveCallbacks[]) {
    return {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          callbacksList.push(callbacks);
          const session = {
            setupComplete: { sessionId: `s-${callbacksList.length}` },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: `s-${callbacksList.length}` },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;
  }

  it('preserves utteranceStartAtMs when retiring socket receives server-final during proactive rotation', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const finals: Array<{ text: string; startAt?: number }> = [];

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      rotateIntervalMs: 500,
      clientFactory: () => createMockLiveClient(callbacksList),
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (text, _lang, startAt) => finals.push({ text, startAt }),
        onError: () => {},
      },
    });

    vi.setSystemTime(1_000);
    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    vi.setSystemTime(1_200);
    transcriber.sendPcmChunk('AAAA', 0.25);
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Started before rotation' },
      },
    } as unknown as LiveServerMessage);

    // Advance past rotateIntervalMs so hot-swap connects session 2
    await vi.advanceTimersByTimeAsync(510);
    expect(callbacksList).toHaveLength(2);

    // Retiring socket emits final transcript later
    vi.setSystemTime(2_000);
    callbacksList[0].onmessage({
      serverContent: {
        inputTranscription: { text: 'Started before rotation complete.' },
      },
    } as unknown as LiveServerMessage);

    expect(finals).toEqual([
      { text: 'Started before rotation complete.', startAt: 1_200 },
    ]);
    transcriber.close();
  });

  it('preserves utteranceStartAtMs on rotation-drain timeout when retiring socket stays silent', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const finals: Array<{ text: string; startAt?: number }> = [];

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      rotateIntervalMs: 2500,
      clientFactory: () => createMockLiveClient(callbacksList),
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (text, _lang, startAt) => finals.push({ text, startAt }),
        onError: () => {},
      },
    });

    vi.setSystemTime(5_000);
    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    vi.setSystemTime(5_200);
    transcriber.sendPcmChunk('AAAA', 0.25);
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Leftover interim phrase' },
      },
    } as unknown as LiveServerMessage);

    // Rotate + wait 1400ms drain timer
    await vi.advanceTimersByTimeAsync(2510);
    expect(callbacksList).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(1450);

    expect(finals).toEqual([
      { text: 'Leftover interim phrase', startAt: 5_200 },
    ]);
    transcriber.close();
  });

  it('preserves utteranceStartAtMs on reconnect-flush after unexpected socket drop', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const finals: Array<{ text: string; startAt?: number }> = [];

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      reconnectBaseDelayMs: 0,
      clientFactory: () => createMockLiveClient(callbacksList),
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (text, _lang, startAt) => finals.push({ text, startAt }),
        onError: () => {},
      },
    });

    vi.setSystemTime(20_000);
    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    vi.setSystemTime(20_300);
    transcriber.sendPcmChunk('AAAA', 0.25);
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Dropped mid sentence' },
      },
    } as unknown as LiveServerMessage);

    vi.setSystemTime(21_000);
    callbacksList[0].onclose?.({ code: 1006, reason: 'network drop' } as CloseEvent);
    await vi.advanceTimersByTimeAsync(10);

    expect(finals).toEqual([
      { text: 'Dropped mid sentence', startAt: 20_300 },
    ]);
    transcriber.close();
  });
});

describe('Wave 1: MobileAudioCapture Constraints & Lazy Fallback Buffering', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('requests standard (EC/NS/AGC true) by default, broadcast (all false) when selected, and stops retaining PCM frames after disableFallbackBuffering()', async () => {
    const getUserMediaSpy = vi.fn(async () => ({
      getTracks: () => [
        {
          stop: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
        },
      ],
    }));

    const processorRef: {
      current: {
        onaudioprocess: ((e: { inputBuffer: { getChannelData: () => Float32Array } }) => void) | null;
        connect: ReturnType<typeof vi.fn>;
        disconnect: ReturnType<typeof vi.fn>;
      } | null;
    } = { current: null };

    class MockAudioContext {
      sampleRate = 16000;
      state = 'running';
      destination = {};
      audioWorklet = undefined;
      resume = vi.fn(async () => {});
      close = vi.fn(async () => {});
      addEventListener = vi.fn();
      removeEventListener = vi.fn();
      createMediaStreamSource = vi.fn(() => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createGain = vi.fn(() => ({
        gain: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createScriptProcessor = vi.fn(() => {
        const proc = {
          onaudioprocess: null,
          connect: vi.fn(),
          disconnect: vi.fn(),
        };
        processorRef.current = proc;
        return proc;
      });
    }

    const origMediaDevices = navigator.mediaDevices;
    const origAudioCtx = window.AudioContext;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: getUserMediaSpy },
    });
    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: MockAudioContext,
    });

    try {
      const capture = new MobileAudioCapture();
      const receivedChunks: number[] = [];
      await capture.start((chunk) => {
        receivedChunks.push(chunk.rms);
      });

      expect(getUserMediaSpy).toHaveBeenCalledTimes(1);
      expect(getUserMediaSpy).toHaveBeenCalledWith({
        audio: expect.objectContaining({
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        }),
      });

      const loudFrame = new Float32Array(1600);
      for (let i = 0; i < loudFrame.length; i++) {
        loudFrame[i] = 0.3 * Math.sin((2 * Math.PI * 400 * i) / 16000);
      }
      processorRef.current?.onaudioprocess?.({
        inputBuffer: { getChannelData: () => loudFrame },
      });
      expect(receivedChunks).toHaveLength(1);
      expect(capture.hasAudibleSignal()).toBe(true);
      expect(capture.exportFallbackWavBase64()).not.toBeNull();

      // Disabling fallback buffering clears stored audio and ignores subsequent frames for fallback buffer
      capture.disableFallbackBuffering();
      expect(capture.hasAudibleSignal()).toBe(false);
      expect(capture.exportFallbackWavBase64()).toBeNull();

      processorRef.current?.onaudioprocess?.({
        inputBuffer: { getChannelData: () => loudFrame },
      });
      expect(receivedChunks).toHaveLength(2); // still delivered to live/eco consumer
      expect(capture.hasAudibleSignal()).toBe(false);
      expect(capture.exportFallbackWavBase64()).toBeNull();

      await capture.stop();

      // Broadcast profile disables browser EC/NS/AGC
      await capture.start(() => {}, undefined, { captureProfile: 'broadcast' });
      expect(getUserMediaSpy).toHaveBeenLastCalledWith({
        audio: expect.objectContaining({
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        }),
      });

      await capture.stop();
    } finally {
      Object.defineProperty(navigator, 'mediaDevices', {
        configurable: true,
        value: origMediaDevices,
      });
      Object.defineProperty(window, 'AudioContext', {
        configurable: true,
        value: origAudioCtx,
      });
    }
  });
});

describe('Wave 1: Streaming Chunk Stall Timeout & Abort', () => {
  it('streamStructuredSummary resets partial output and retries when a chunk stalls past chunkTimeoutMs', async () => {
    let calls = 0;
    const chunks: string[] = [];
    const mockClient = {
      models: {
        generateContentStream: async () => {
          calls++;
          if (calls === 1) {
            async function* stallingGen() {
              yield { text: '卡住前的半段內容' };
              await new Promise(() => {
                // intentionally stall forever
              });
            }
            return stallingGen();
          }
          async function* okGen() {
            yield { text: '### 💡 主要重點\n- 重試成功' };
          }
          return okGen();
        },
      },
    } as unknown as GoogleGenAI;

    const result = await streamStructuredSummary({
      apiKey: 'k',
      segments: [makeSeg()],
      chunkTimeoutMs: 40,
      retryBaseDelayMs: 10,
      onChunk: (partial) => chunks.push(partial),
      clientFactory: () => mockClient,
    });

    expect(calls).toBe(2);
    expect(chunks).toEqual([
      '卡住前的半段內容',
      '',
      '### 💡 主要重點\n- 重試成功',
    ]);
    expect(result).toBe('### 💡 主要重點\n- 重試成功');
  });

  it('streamFollowUpAnswer retries on chunk stall and aborts immediately without retrying when AbortSignal fires', async () => {
    // 1. Stall retry succeeds
    let qaCalls = 0;
    const qaChunks: string[] = [];
    const stallThenOkClient = {
      models: {
        generateContentStream: async () => {
          qaCalls++;
          if (qaCalls === 1) {
            async function* stallingGen() {
              yield { text: '半截回答' };
              await new Promise(() => {});
            }
            return stallingGen();
          }
          async function* okGen() {
            yield { text: '完整回答' };
          }
          return okGen();
        },
      },
    } as unknown as GoogleGenAI;

    const answer = await streamFollowUpAnswer({
      apiKey: 'k',
      segments: [makeSeg()],
      summaryMarkdown: '摘要',
      chatHistory: [],
      question: '結論是什麼？',
      chunkTimeoutMs: 40,
      retryBaseDelayMs: 10,
      onChunk: (partial) => qaChunks.push(partial),
      clientFactory: () => stallThenOkClient,
    });
    expect(qaCalls).toBe(2);
    expect(qaChunks).toEqual(['半截回答', '', '完整回答']);
    expect(answer).toBe('完整回答');

    // 2. Abort during stalled chunk exits immediately without retrying
    let abortCalls = 0;
    const controller = new AbortController();
    const abortingClient = {
      models: {
        generateContentStream: async () => {
          abortCalls++;
          async function* stalledGen() {
            yield { text: '開頭' };
            setTimeout(() => controller.abort(), 15);
            await new Promise(() => {});
          }
          return stalledGen();
        },
      },
    } as unknown as GoogleGenAI;

    const t0 = performance.now();
    await expect(
      streamFollowUpAnswer({
        apiKey: 'k',
        segments: [makeSeg()],
        summaryMarkdown: '摘要',
        chatHistory: [],
        question: '卡住測試',
        chunkTimeoutMs: 5_000,
        retryBaseDelayMs: 10,
        signal: controller.signal,
        onChunk: () => {},
        clientFactory: () => abortingClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(abortCalls).toBe(1);
    expect(performance.now() - t0).toBeLessThan(300);
  });
});

describe('Wave 1: Transcript CSS Parity & Defined Tokens', () => {
  it('defines styles for .transcript-stream and .segment-card and removes undefined --border-subtle', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/index.css'), 'utf8');
    const listTsx = readFileSync(
      resolve(process.cwd(), 'src/components/BilingualTranscriptList.tsx'),
      'utf8'
    );

    expect(listTsx).toContain('className="transcript-stream"');
    expect(listTsx).toContain('className="segment-card"');
    expect(css).toMatch(/\.transcript-stream\b/);
    expect(css).toMatch(/\.segment-card\b/);
    expect(css).toContain('content-visibility: auto');
    expect(css).not.toContain('--border-subtle');
  });
});
