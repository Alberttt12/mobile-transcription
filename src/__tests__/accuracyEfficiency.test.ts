import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { getCachedGeminiClient } from '../config/geminiConfig';
import { encodePcmChunksToWavBase64 } from '../services/audioCapture';
import {
  needsTranslationRepair,
  ParallelTranslationQueue,
  parseCustomVocabularyTerms,
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  translateSegmentBatch,
  translateUtteranceFast,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { loadAppSettings, saveAppSettings } from '../services/storage';
import { TranslationBatchScheduler } from '../services/transcriptStore';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import type { TranscriptSegment } from '../types/recording';
import {
  computeSpeechBandRms,
  normalizeQuietPcmChunks,
} from '../utils/pcmUtils';

function decodeWavSamples(wavBase64: string): Int16Array {
  const binary = atob(wavBase64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Int16Array(bytes.buffer.slice(44));
}

function makeSeg(id: string, verbatimText: string): TranscriptSegment {
  return {
    id,
    timestampMs: 0,
    formattedTime: '00:00',
    verbatimText,
    translatedText: '',
    translationStatus: 'pending',
  };
}

describe('Audio Filtering & Quiet Peak Normalization', () => {
  it('computeSpeechBandRms strongly attenuates 30Hz rumble + DC offset while passing 400Hz speech', () => {
    const sampleRate = 16000;
    const len = 3200; // 200ms
    const rumble = new Float32Array(len);
    const speech = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      rumble[i] = 0.25 + 0.15 * Math.sin((2 * Math.PI * 30 * i) / sampleRate);
      speech[i] = 0.15 * Math.sin((2 * Math.PI * 400 * i) / sampleRate);
    }

    const rumbleRms = computeSpeechBandRms(rumble, sampleRate, 85);
    const speechRms = computeSpeechBandRms(speech, sampleRate, 85);

    expect(speechRms).toBeGreaterThan(0.25);
    expect(rumbleRms).toBeLessThan(speechRms * 0.6);
  });

  it('normalizeQuietPcmChunks boosts quiet speech (capped at 4x), skips silence/loud audio, and never mutates input', () => {
    const quiet = new Int16Array([0, 2000, -1500, 1000]);
    const originalCopy = new Int16Array(quiet);
    const boosted = normalizeQuietPcmChunks([quiet]);
    expect(boosted[0]).not.toBe(quiet);
    expect(quiet).toEqual(originalCopy); // immutable
    expect(boosted[0][1]).toBe(8000); // 2000 * 4.0 cap
    expect(boosted[0][2]).toBe(-6000);

    const silent = new Int16Array([0, 100, -250, 500]);
    const silentOut = normalizeQuietPcmChunks([silent]);
    expect(silentOut[0]).toBe(silent); // peak < 600 untouched

    const loud = new Int16Array([0, 15000, -12000]);
    const loudOut = normalizeQuietPcmChunks([loud]);
    expect(loudOut[0]).toBe(loud); // peak >= 11000 untouched

    // Default encodePcmChunksToWavBase64 preserves exact samples; normalizeQuiet boosts them
    const rawWav = decodeWavSamples(encodePcmChunksToWavBase64([quiet], 16000));
    const normWav = decodeWavSamples(
      encodePcmChunksToWavBase64([quiet], 16000, { normalizeQuiet: true })
    );
    expect(rawWav).toEqual(quiet);
    expect(normWav[1]).toBe(8000);
  });
});

describe('Anti-Lock-On Adaptive VAD', () => {
  it('LiveVadStreamGate adapts upward to sustained 0.025 background noise rise and detects silence pause', () => {
    let pauses = 0;
    const gate = new LiveVadStreamGate({
      onForwardChunk: () => {},
      onSilencePause: () => {
        pauses++;
      },
    });

    // Begin speaking with loud voice
    for (let i = 0; i < 5; i++) {
      gate.processChunk({ base64Pcm: 'voice', rms: 0.25 });
    }
    expect(gate.getStats().isSpeaking).toBe(true);

    // Background noise rises to 0.025 (window 1 contains the initial 0.25 spike; ~255 frames adapt + 14-frame hangover)
    for (let i = 0; i < 280; i++) {
      gate.processChunk({ base64Pcm: 'fan', rms: 0.025 });
    }

    expect(pauses).toBeGreaterThanOrEqual(1);
    expect(gate.getStats().isSpeaking).toBe(false);
  });

  it('EcoVadSegmenter adapts upward to sustained 0.025 background noise rise and cuts utterance', () => {
    const emitted: Array<{ durationMs: number }> = [];
    const chunk = new Int16Array(1600).fill(500);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push({ durationMs: u.durationMs }),
    });

    for (let i = 1; i <= 5; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.25 }, i * 100);
    }
    for (let i = 6; i <= 285; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.025 }, i * 100);
    }

    expect(emitted.length).toBeGreaterThanOrEqual(1);
    expect(segmenter.getStats().isSpeaking).toBe(false);
  });
});

describe('GeminiLiveTranscriber Accuracy & Latency Upgrades', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('settles stopAndFlush immediately when already finalized with no pending interim', async () => {
    let cb: LiveCallbacks | undefined;
    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          cb = callbacks;
          const session = {
            setupComplete: { sessionId: 's1' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: 's1' },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      finalFlushMaxWaitMs: 1400,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    await transcriber.connect();
    transcriber.sendPcmChunk('AAAA', 0.2);
    cb?.onmessage({
      serverContent: {
        inputTranscription: { text: 'Already finalized sentence.' },
      },
    } as unknown as LiveServerMessage);

    const t0 = performance.now();
    await transcriber.stopAndFlush();
    expect(performance.now() - t0).toBeLessThan(120);
  });

  it('reports utteranceStartAtMs from speech onset and filters pure non-speech tags', async () => {
    vi.useFakeTimers();
    let cb: LiveCallbacks | undefined;
    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          cb = callbacks;
          const session = {
            setupComplete: { sessionId: 's2' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: 's2' },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const finals: Array<{ text: string; startAt?: number }> = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (text, _lang, startAt) => finals.push({ text, startAt }),
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    vi.setSystemTime(10_000);
    transcriber.sendPcmChunk('AAAA', 0.25);
    await vi.advanceTimersByTimeAsync(3_500);
    cb?.onmessage({
      serverContent: {
        inputTranscription: { text: '[silence]', languageCode: 'en-US' },
      },
    } as unknown as LiveServerMessage);
    cb?.onmessage({
      serverContent: {
        inputTranscription: { text: '(music)', languageCode: 'en-US' },
      },
    } as unknown as LiveServerMessage);
    expect(finals).toHaveLength(0);

    vi.setSystemTime(12_000);
    transcriber.sendPcmChunk('BBBB', 0.25);
    cb?.onmessage({
      serverContent: {
        interimInputTranscription: { text: 'The silence' },
      },
    } as unknown as LiveServerMessage);
    vi.setSystemTime(16_000);
    cb?.onmessage({
      serverContent: {
        inputTranscription: {
          text: 'The silence in the room was dramatic.',
          languageCode: 'en-US',
        },
      },
    } as unknown as LiveServerMessage);

    expect(finals).toEqual([
      { text: 'The silence in the room was dramatic.', startAt: 12_000 },
    ]);
    transcriber.close();
  });

  it('closes retiring socket immediately when retiring server-final arrives', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const closeSpies: Array<ReturnType<typeof vi.fn>> = [];

    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          callbacksList.push(callbacks);
          const close = vi.fn();
          closeSpies.push(close);
          const session = {
            setupComplete: { sessionId: `rot-${callbacksList.length}` },
            sendRealtimeInput: () => {},
            close,
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: `rot-${callbacksList.length}` },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const finals: string[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      rotateIntervalMs: 500,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (t) => finals.push(t),
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    await vi.advanceTimersByTimeAsync(510);
    expect(callbacksList).toHaveLength(2);
    expect(closeSpies[0]).not.toHaveBeenCalled();

    // Retiring socket receives final transcript -> must close right away without waiting 1400ms
    callbacksList[0].onmessage({
      serverContent: {
        inputTranscription: { text: 'Retiring final words.' },
      },
    } as unknown as LiveServerMessage);

    expect(finals).toEqual(['Retiring final words.']);
    expect(closeSpies[0]).toHaveBeenCalledTimes(1);
    transcriber.close();
  });
});

describe('Bilingual Context Pairs, Glossary, Echo Repair, Client Cache & Adaptive Queue', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('reuses cached Gemini client per API key and deduplicates custom vocabulary terms', () => {
    const a1 = getCachedGeminiClient('key-alpha');
    const a2 = getCachedGeminiClient('  key-alpha  ');
    const b1 = getCachedGeminiClient('key-beta');
    expect(a1).toBe(a2);
    expect(a1).not.toBe(b1);

    expect(
      parseCustomVocabularyTerms('Kubernetes, okr；OKR\nFlashNote, kubernetes; React')
    ).toEqual(['Kubernetes', 'okr', 'FlashNote', 'React']);
  });

  it('persists apiRateTier defaulting to auto', () => {
    expect(loadAppSettings().apiRateTier).toBe('auto');
    saveAppSettings({
      apiKey: 'AIzaTest',
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      customVocabulary: '',
      transcriptionMode: 'live',
      vadEnabled: true,
      apiRateTier: 'paid',
    });
    expect(loadAppSettings().apiRateTier).toBe('paid');
  });

  it('detects Japanese Kana and Korean Hangul echoes when targetLanguage is 繁體中文', () => {
    expect(
      needsTranslationRepair(
        'こんにちは、今日の会議を始めます。',
        'こんにちは、今日の会議を始めます。',
        '繁體中文'
      )
    ).toBe(true);
    expect(
      needsTranslationRepair(
        'こんにちは、今日の会議を始めます。',
        '大家好，我們開始今天的會議。',
        '繁體中文'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair('안녕하세요 회의 시작합니다', '안녕하세요 회의 시작합니다', '繁體中文')
    ).toBe(true);
    expect(
      needsTranslationRepair('안녕하세요 회의 시작합니다', '大家好，會議開始了。', '繁體中文')
    ).toBe(false);
  });

  it('injects bilingual 原文 => 譯文 context across single, batch (with rolling repair), and Eco WAV calls, and filters hallucinations', async () => {
    const prompts: string[] = [];
    const mockClient = {
      models: {
        generateContent: async (req: { contents: unknown }) => {
          const text =
            typeof req.contents === 'string'
              ? req.contents
              : (req.contents as Array<{ text?: string }>).find((p) => p.text)?.text ?? '';
          prompts.push(text);
          if (prompts.length === 1) {
            return { text: '好的，我們繼續。' };
          }
          if (prompts.length === 2) {
            return {
              text: JSON.stringify({
                translations: [{ id: 'b1', translation: '先部署叢集。' }],
              }),
            };
          }
          if (prompts.length === 3) {
            return { text: '再驗證延遲。' };
          }
          if (prompts.length === 4) {
            return {
              text: JSON.stringify({
                verbatim: '[silence]',
                translation: '',
                language: 'en-US',
              }),
            };
          }
          return {
            text: JSON.stringify({
              verbatim: 'Cluster is ready.',
              translation: '叢集已就緒。',
              language: 'en-US',
            }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    await translateUtteranceFast({
      apiKey: 'k',
      verbatimText: 'Okay, let us proceed.',
      targetLanguage: '繁體中文',
      recentContext: ['We use Kubernetes.'],
      recentPairs: [{ verbatim: 'We use Kubernetes.', translated: '我們使用 Kubernetes 叢集。' }],
      clientFactory: () => mockClient,
    });
    expect(prompts[0]).toContain('原文：We use Kubernetes. => 譯文：我們使用 Kubernetes 叢集。');

    const batchRes = await translateSegmentBatch({
      apiKey: 'k',
      items: [
        { id: 'b1', verbatimText: 'First deploy the cluster.' },
        { id: 'b2', verbatimText: 'Then verify latency.' },
      ],
      targetLanguage: '繁體中文',
      recentContext: [],
      recentPairs: [{ verbatim: 'Intro sentence.', translated: '開場句子。' }],
      clientFactory: () => mockClient,
    });
    expect(prompts[1]).toContain('原文：Intro sentence. => 譯文：開場句子。');
    // Fallback repair for b2 receives freshly translated b1!
    expect(prompts[2]).toContain('原文：First deploy the cluster. => 譯文：先部署叢集。');
    expect(batchRes.get('b1')?.translatedText).toBe('先部署叢集。');
    expect(batchRes.get('b2')?.translatedText).toBe('再驗證延遲。');

    const silentEco = await transcribeAndTranslateWavEco({
      apiKey: 'k',
      wavBase64: 'AAAA',
      targetLanguage: '繁體中文',
      recentPairs: [{ verbatim: 'Prev.', translated: '前句。' }],
      clientFactory: () => mockClient,
    });
    expect(prompts[3]).toContain('原文：Prev. => 譯文：前句。');
    expect(silentEco).toEqual({ verbatimText: '', translatedText: '' });

    const validEco = await transcribeAndTranslateWavEco({
      apiKey: 'k',
      wavBase64: 'BBBB',
      targetLanguage: '繁體中文',
      recentPairs: [{ verbatim: 'Prev.', translated: '前句。' }],
      clientFactory: () => mockClient,
    });
    expect(validEco.verbatimText).toBe('Cluster is ready.');
  });

  it('injects customVocabulary in summary and Q&A prompts without changing streamConfig', async () => {
    const calls: Array<Record<string, unknown>> = [];
    const mockClient = {
      models: {
        generateContentStream: async (req: Record<string, unknown>) => {
          calls.push(req);
          async function* stream() {
            yield { text: 'OK' };
          }
          return stream();
        },
      },
    } as unknown as GoogleGenAI;

    await streamStructuredSummary({
      apiKey: 'k',
      segments: [makeSeg('1', 'We shipped FlashNote AI.')],
      customVocabulary: 'FlashNote AI, Gemini Helium',
      onChunk: () => {},
      clientFactory: () => mockClient,
    });
    await streamFollowUpAnswer({
      apiKey: 'k',
      segments: [makeSeg('1', 'We shipped FlashNote AI.')],
      summaryMarkdown: '### 💡 主要重點\n- Shipped.',
      chatHistory: [],
      question: 'What shipped?',
      customVocabulary: 'FlashNote AI',
      onChunk: () => {},
      clientFactory: () => mockClient,
    });

    expect(
      String((calls[0].config as Record<string, unknown>).systemInstruction)
    ).toContain('FlashNote AI, Gemini Helium');
    expect(
      String((calls[1].config as Record<string, unknown>).systemInstruction)
    ).toContain('FlashNote AI');
    expect(Object.keys(calls[0].config as Record<string, unknown>).sort()).toEqual([
      'systemInstruction',
      'thinkingConfig',
    ]);
  });

  it('ParallelTranslationQueue adaptivePacing bursts quickly, throttles after 429, and expediteIfSafe respects cooldown', async () => {
    vi.useFakeTimers();
    const starts: number[] = [];
    const queue = new ParallelTranslationQueue(1, {
      minIntervalMs: 4200,
      maxRequestsPerMinute: 14,
      adaptivePacing: {
        burstRequests: 2,
        burstIntervalMs: 300,
        highWaterRpm: 4,
        mediumIntervalMs: 1200,
        steadyIntervalMs: 4000,
        penaltyDurationMs: 60_000,
      },
    });

    for (let i = 0; i < 4; i++) {
      queue.enqueue(async () => {
        starts.push(Date.now());
      });
    }

    await vi.advanceTimersByTimeAsync(10);
    expect(starts).toHaveLength(1);
    expect(queue.isBusyOrThrottled()).toBe(true);

    // Burst spacing ~300ms for job 2
    await vi.advanceTimersByTimeAsync(310);
    expect(starts).toHaveLength(2);

    // Apply 429 cooldown of 5000ms -> expediteIfSafe MUST NOT bypass cooldown
    queue.applyCooldown(5000);
    queue.enqueue(async () => {
      starts.push(Date.now());
    });
    // Wait until pacing timer for job 3 finishes (was 1200ms) so job 3 runs? No, cooldown is checked on next pump; let's test expediteIfSafe directly
    await vi.advanceTimersByTimeAsync(2000);
    expect(starts).toHaveLength(2);

    queue.expediteIfSafe();
    await vi.advanceTimersByTimeAsync(10);
    expect(starts).toHaveLength(2); // still blocked by 429 cooldown

    await vi.advanceTimersByTimeAsync(3100);
    expect(starts).toHaveLength(3);

    // Job 4 is waiting on steadyIntervalMs (4000ms penalty), NOT active cooldown -> expediteIfSafe skips safely!
    queue.expediteIfSafe();
    await vi.advanceTimersByTimeAsync(10);
    expect(starts).toHaveLength(4);
  });

  it('TranslationBatchScheduler holds back early sentence flush while queue is busy', () => {
    vi.useFakeTimers();
    const dispatched: Array<{ ids: string[]; reason: string }> = [];
    let busy = true;

    const scheduler = new TranslationBatchScheduler({
      debounceMs: 1500,
      maxWaitMs: 5000,
      minSentenceFlushChars: 40,
      maxBatchChars: 300,
      maxBatchSize: 4,
      isQueueBusy: () => busy,
      onDispatchBatch: (segs, reason) =>
        dispatched.push({ ids: segs.map((s) => s.id), reason }),
    });

    scheduler.enqueue(makeSeg('s1', 'A'.repeat(45) + '.'));
    expect(dispatched).toHaveLength(0); // held back while busy

    scheduler.enqueue(makeSeg('s2', 'Short continuation.'));
    vi.advanceTimersByTime(1500);
    expect(dispatched).toEqual([{ ids: ['s1', 's2'], reason: 'debounce' }]);

    busy = false;
    scheduler.enqueue(makeSeg('s3', 'B'.repeat(45) + '.'));
    expect(dispatched[1]).toEqual({ ids: ['s3'], reason: 'sentence' });
  });
});
