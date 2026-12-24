import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import {
  getCurrentRpm,
  logApiResponse,
  logBatchDispatch,
  logInterimCommit,
  logRetryEvent,
  recordApiRequestTimestamp,
  resetDebugMetricsForTests,
} from '../services/debugLogger';
import {
  extractHttpStatus,
  extractRetryAfterMs,
  isRateLimitError,
  needsTranslationRepair,
  ParallelTranslationQueue,
  translateSegmentBatch,
  translateUtteranceFast,
  type RetryEventInfo,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { loadAppSettings, saveAppSettings } from '../services/storage';
import {
  appendCommittedSegment,
  patchSegmentById,
  shouldTranslateSegment,
  TranslationBatchScheduler,
  type BatchDispatchReason,
} from '../services/transcriptStore';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import {
  getInputLanguageLabel,
  resolveBcp47LanguageCodes,
  type TranscriptSegment,
} from '../types/recording';

function makeSeg(
  id: string,
  verbatimText: string,
  overrides?: Partial<TranscriptSegment>
): TranscriptSegment {
  return {
    id,
    timestampMs: 0,
    formattedTime: '00:00',
    verbatimText,
    translatedText: '',
    translationStatus: 'pending',
    ...overrides,
  };
}

describe('Stability-First Chunking Defaults', () => {
  it('LiveVadStreamGate ignores 700ms pause and pauses at default 1400ms hangover', () => {
    let pauses = 0;
    const gate = new LiveVadStreamGate({
      onForwardChunk: () => {},
      onSilencePause: () => {
        pauses++;
      },
    });

    gate.processChunk({ base64Pcm: 'speech', rms: 0.2 });
    // 700ms silence must NOT trigger pause under relaxed 1400ms default
    for (let i = 0; i < 7; i++) {
      gate.processChunk({ base64Pcm: `sil-${i}`, rms: 0.005 });
    }
    expect(pauses).toBe(0);
    expect(gate.getStats().isSpeaking).toBe(true);

    // Total 1400ms silence triggers pause
    for (let i = 7; i < 14; i++) {
      gate.processChunk({ base64Pcm: `sil-${i}`, rms: 0.005 });
    }
    expect(pauses).toBe(1);
    expect(gate.getStats().isSpeaking).toBe(false);
  });

  it('EcoVadSegmenter ignores 800ms pause and cuts cleanly at default 1500ms pause', () => {
    const emitted: Array<{ durationMs: number }> = [];
    const chunk = new Int16Array(1600);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push({ durationMs: u.durationMs }),
    });

    for (let i = 1; i <= 5; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.22 }, i * 100);
    }
    // 800ms pause must NOT cut sentence prematurely
    for (let i = 6; i <= 13; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.005 }, i * 100);
    }
    expect(emitted).toHaveLength(0);

    // Reach 1500ms pause -> emits utterance with 400ms trailing pad
    for (let i = 14; i <= 20; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.005 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
    expect(emitted[0].durationMs).toBe(900); // 5 active + 4 trailing pad
  });
});

describe('Pure Segment State Store (Append-Only & Out-of-Order Safe)', () => {
  it('appendCommittedSegment is append-only and deduplicates by id', () => {
    const s1 = makeSeg('s1', 'First sentence.');
    const s2 = makeSeg('s2', 'Second sentence.');

    const after1 = appendCommittedSegment([], s1);
    const dup = appendCommittedSegment(after1, makeSeg('s1', 'Overwritten attempt'));
    expect(dup).toBe(after1);
    expect(dup[0].verbatimText).toBe('First sentence.');

    const after2 = appendCommittedSegment(after1, s2);
    expect(after2.map((s) => s.id)).toEqual(['s1', 's2']);
    expect(after2[0]).toBe(s1);
  });

  it('patchSegmentById updates only matching id, preserves verbatimText, and protects finalized done segments', () => {
    const s1 = makeSeg('s1', 'Hello world', {
      translatedText: '你好世界',
      translationStatus: 'done',
    });
    const s2 = makeSeg('s2', 'Second clause', { translationStatus: 'pending' });
    const base = [s1, s2];

    // Stale async response tries to overwrite finalized s1 -> ignored
    const protectedState = patchSegmentById(base, 's1', {
      translatedText: '舊的覆寫譯文',
      translationStatus: 'error',
    });
    expect(protectedState).toBe(base);
    expect(protectedState[0].translatedText).toBe('你好世界');
    expect(protectedState[0].translationStatus).toBe('done');

    // Out-of-order response updates only s2 while leaving s1 untouched
    const updatedS2 = patchSegmentById(base, 's2', {
      translatedText: '第二句',
      translationStatus: 'done',
      verbatimText: 'SHOULD_NOT_MUTATE',
    } as Parameters<typeof patchSegmentById>[2]);
    expect(updatedS2[0]).toBe(s1);
    expect(updatedS2[1].translatedText).toBe('第二句');
    expect(updatedS2[1].verbatimText).toBe('Second clause');

    // Explicit allowOverwriteDone permits manual retry updates
    const forced = patchSegmentById(
      base,
      's1',
      { translatedText: '重試後譯文', translationStatus: 'done' },
      { allowOverwriteDone: true }
    );
    expect(forced[0].translatedText).toBe('重試後譯文');
  });

  it('shouldTranslateSegment skips empty, audioRetryPending, and already finalized segments unless forced', () => {
    expect(shouldTranslateSegment(makeSeg('1', '   '))).toBe(false);
    expect(
      shouldTranslateSegment(makeSeg('2', 'text', { audioRetryPending: true }))
    ).toBe(false);
    expect(
      shouldTranslateSegment(
        makeSeg('3', 'Hello', {
          translatedText: '你好',
          translationStatus: 'done',
        })
      )
    ).toBe(false);
    expect(
      shouldTranslateSegment(
        makeSeg('3', 'Hello', {
          translatedText: '你好',
          translationStatus: 'done',
        }),
        { force: true }
      )
    ).toBe(true);
  });
});

describe('TranslationBatchScheduler', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('coalesces short segments via debounce, deduplicates IDs, and flushes on maxWait', () => {
    vi.useFakeTimers();
    const dispatched: Array<{ ids: string[]; reason: BatchDispatchReason }> = [];
    const scheduler = new TranslationBatchScheduler({
      debounceMs: 2000,
      maxWaitMs: 5000,
      minSentenceFlushChars: 100,
      maxBatchChars: 220,
      maxBatchSize: 5,
      onDispatchBatch: (segs, reason) =>
        dispatched.push({ ids: segs.map((s) => s.id), reason }),
    });

    scheduler.enqueue(makeSeg('a', 'Short one'));
    scheduler.enqueue(makeSeg('a', 'Duplicate ignored'));
    expect(scheduler.pendingCount).toBe(1);

    vi.advanceTimersByTime(1500);
    scheduler.enqueue(makeSeg('b', 'Short two'));
    vi.advanceTimersByTime(1500);
    expect(dispatched).toHaveLength(0); // debounce reset

    vi.advanceTimersByTime(600);
    expect(dispatched).toEqual([{ ids: ['a', 'b'], reason: 'debounce' }]);

    // maxWait forces flush even with continuous arrivals resetting debounce
    scheduler.enqueue(makeSeg('c', 'one'));
    vi.advanceTimersByTime(1900);
    scheduler.enqueue(makeSeg('d', 'two'));
    vi.advanceTimersByTime(1900);
    scheduler.enqueue(makeSeg('e', 'three'));
    vi.advanceTimersByTime(1300);
    expect(dispatched[1]).toEqual({ ids: ['c', 'd', 'e'], reason: 'max-wait' });
  });

  it('flushes immediately on complete sentence >= 100 chars, size >= maxBatchSize, or flushNow()', () => {
    const dispatched: Array<{ ids: string[]; reason: BatchDispatchReason }> = [];
    const scheduler = new TranslationBatchScheduler({
      debounceMs: 10_000,
      maxWaitMs: 20_000,
      minSentenceFlushChars: 100,
      maxBatchChars: 220,
      maxBatchSize: 3,
      onDispatchBatch: (segs, reason) =>
        dispatched.push({ ids: segs.map((s) => s.id), reason }),
    });

    const longSentence = 'A'.repeat(102) + '.';
    scheduler.enqueue(makeSeg('s1', longSentence));
    expect(dispatched).toEqual([{ ids: ['s1'], reason: 'sentence' }]);

    scheduler.enqueue(makeSeg('s2', 'Clause one'));
    scheduler.enqueue(makeSeg('s3', 'Clause two'));
    scheduler.enqueue(makeSeg('s4', 'Clause three'));
    expect(dispatched[1]).toEqual({ ids: ['s2', 's3', 's4'], reason: 'size' });

    scheduler.enqueue(makeSeg('s5', 'Trailing clause'));
    scheduler.flushNow('flush');
    expect(dispatched[2]).toEqual({ ids: ['s5'], reason: 'flush' });
    scheduler.clear();
  });
});

describe('GeminiLiveTranscriber Flush-on-Restart & Retiring Socket Isolation', () => {
  it('commits pending interim BEFORE reconnecting on unexpected onclose', async () => {
    const callbacksList: LiveCallbacks[] = [];
    const eventOrder: string[] = [];

    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          eventOrder.push(`connect-${callbacksList.length + 1}`);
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

    const finals: string[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      reconnectBaseDelayMs: 1,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (text) => {
          eventOrder.push(`final:${text}`);
          finals.push(text);
        },
        onError: () => {},
      },
    });

    await transcriber.connect();
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'uncommitted words before drop' },
      },
    } as unknown as LiveServerMessage);

    callbacksList[0].onclose?.({ reason: '1006 lost' } as CloseEvent);

    await vi.waitFor(() => {
      expect(callbacksList.length).toBe(2);
    });

    expect(finals).toEqual(['uncommitted words before drop']);
    expect(eventOrder.indexOf('final:uncommitted words before drop')).toBeLessThan(
      eventOrder.indexOf('connect-2')
    );
    transcriber.close();
  });

  it('isolates retiring socket messages during proactive rotation and commits unfinalized retiring interim on drain', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];

    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          callbacksList.push(callbacks);
          const session = {
            setupComplete: { sessionId: `rot-${callbacksList.length}` },
            sendRealtimeInput: () => {},
            close: () => {},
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
    const interims: string[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      rotateIntervalMs: 1000,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: (t) => interims.push(t),
        onFinalSegment: (t) => finals.push(t),
        onError: () => {},
      },
    });

    const connectPromise = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectPromise;

    // Socket 1 has pending interim before rotation fires
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'socket1 pending phrase' },
      },
    } as unknown as LiveServerMessage);

    // Trigger proactive rotation to Socket 2
    await vi.advanceTimersByTimeAsync(1010);
    expect(callbacksList.length).toBe(2);

    // Socket 2 starts showing live interim text
    callbacksList[1].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'socket2 fresh speech' },
      },
    } as unknown as LiveServerMessage);

    // Late final from retiring Socket 1 must NOT wipe Socket 2's live interim
    const interimCountBefore = interims.length;
    callbacksList[0].onmessage({
      serverContent: {
        inputTranscription: { text: 'socket1 final phrase' },
      },
    } as unknown as LiveServerMessage);
    expect(interims.length).toBe(interimCountBefore);
    expect(finals).toEqual(['socket1 final phrase']);

    // Drain timer finishes without duplicate commit
    await vi.advanceTimersByTimeAsync(900);
    expect(finals).toEqual(['socket1 final phrase']);
    transcriber.close();
  });

  it('commits remaining interim on reconnect exhaustion before surfacing error', async () => {
    let attempts = 0;
    let firstCb: LiveCallbacks | undefined;

    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          attempts++;
          if (attempts > 1) {
            throw new Error('503 persistent');
          }
          firstCb = callbacks;
          const session = {
            setupComplete: { sessionId: 's-1' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: 's-1' },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const finals: string[] = [];
    const errors: Error[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      maxReconnectAttempts: 2,
      reconnectBaseDelayMs: 1,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: (t) => finals.push(t),
        onError: (e) => errors.push(e),
      },
    });

    await transcriber.connect();
    firstCb?.onmessage({
      serverContent: {
        interimInputTranscription: { text: 'saved before exhaustion' },
      },
    } as unknown as LiveServerMessage);

    firstCb?.onclose?.({ reason: '1006 lost' } as CloseEvent);
    await vi.waitFor(() => {
      expect(errors).toHaveLength(1);
    });
    expect(finals).toEqual(['saved before exhaustion']);
    transcriber.close();
  });
});

describe('ParallelTranslationQueue Rate Limiting & Cooldown', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('enforces sequential execution (maxConcurrency = 1), minIntervalMs, RPM window, and applyCooldown', async () => {
    vi.useFakeTimers();
    const starts: number[] = [];
    let active = 0;
    let peak = 0;
    const throttlingEvents: boolean[] = [];

    const queue = new ParallelTranslationQueue(1, {
      minIntervalMs: 1000,
      maxRequestsPerMinute: 2,
      onPacingStateChange: (state) => {
        throttlingEvents.push(state.isThrottled);
      },
    });

    for (let i = 0; i < 3; i++) {
      queue.enqueue(async () => {
        active++;
        peak = Math.max(peak, active);
        starts.push(Date.now());
        await Promise.resolve();
        active--;
      });
    }

    // Job 1 starts immediately
    await vi.advanceTimersByTimeAsync(10);
    expect(starts).toHaveLength(1);

    // Apply 429 cooldown of 3000ms -> Job 2 waits past minInterval
    queue.applyCooldown(3000);
    await vi.advanceTimersByTimeAsync(1500);
    expect(starts).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(2000);
    expect(starts).toHaveLength(2);

    // Job 3 is blocked by maxRequestsPerMinute = 2 until 60s window expires
    await vi.advanceTimersByTimeAsync(10_000);
    expect(starts).toHaveLength(2);

    await vi.advanceTimersByTimeAsync(50_000);
    expect(starts).toHaveLength(3);
    expect(peak).toBe(1);
    expect(throttlingEvents).toContain(true);
  });
});

describe('translateSegmentBatch & 429 Error Helpers', () => {
  it('extracts HTTP status, rate limit flag, and Retry-After duration', () => {
    const err429 = Object.assign(new Error('429 Too Many Requests. Please retry in 4.5s'), {
      status: 429,
    });
    expect(extractHttpStatus(err429)).toBe(429);
    expect(isRateLimitError(err429)).toBe(true);
    expect(extractRetryAfterMs(err429)).toBe(4500);

    const headerErr = {
      status: 429,
      headers: { 'retry-after': '7' },
      message: 'RESOURCE_EXHAUSTED',
    };
    expect(extractRetryAfterMs(headerErr)).toBe(7000);
    expect(isRateLimitError(new Error('503 Service Unavailable'))).toBe(false);
  });

  it('translates multiple segments in 1 call by ID, falls back individually for missing items, and invokes onRetry on 429', async () => {
    const calls: string[] = [];
    const retryEvents: RetryEventInfo[] = [];

    const mockClient = {
      models: {
        generateContent: async (req: { contents: string }) => {
          calls.push(req.contents);
          if (calls.length === 1) {
            throw Object.assign(new Error('429 RESOURCE_EXHAUSTED'), {
              status: 429,
            });
          }
          if (calls.length === 2) {
            // Return only seg-1, omit seg-2 to test individual fallback
            return {
              text: JSON.stringify({
                translations: [{ id: 'seg-1', translation: '第一句翻譯完成。' }],
              }),
            };
          }
          return { text: '第二句備援翻譯完成。' };
        },
      },
    } as unknown as GoogleGenAI;

    const outcomes = await translateSegmentBatch({
      apiKey: 'test-key',
      items: [
        { id: 'seg-1', verbatimText: 'First complete sentence.' },
        { id: 'seg-2', verbatimText: 'Second complete sentence.' },
      ],
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      recentContext: [],
      retryDelayMs: 1,
      clientFactory: () => mockClient,
      onRetry: (info) => retryEvents.push(info),
    });

    expect(calls).toHaveLength(3); // 1 failed 429 batch + 1 succeeded batch + 1 fallback for seg-2
    expect(outcomes.get('seg-1')).toEqual({ translatedText: '第一句翻譯完成。' });
    expect(outcomes.get('seg-2')).toEqual({ translatedText: '第二句備援翻譯完成。' });
    expect(retryEvents).toHaveLength(1);
    expect(retryEvents[0].statusCode).toBe(429);
    expect(retryEvents[0].isRateLimited).toBe(true);
  });
});

describe('Debug Logger RPM Tracking', () => {
  beforeEach(() => {
    resetDebugMetricsForTests();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('tracks rolling 60s RPM and emits concise [FlashNote] logs', () => {
    const debugSpy = vi.spyOn(console, 'debug').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});

    const base = 1_000_000;
    expect(recordApiRequestTimestamp(base)).toBe(1);
    expect(recordApiRequestTimestamp(base + 15_000)).toBe(2);
    expect(getCurrentRpm(base + 30_000)).toBe(2);
    expect(getCurrentRpm(base + 61_000)).toBe(1);

    logInterimCommit({ source: 'reconnect-flush', chars: 42 });
    logBatchDispatch({
      segmentCount: 2,
      totalChars: 130,
      reason: 'sentence',
      ids: ['s1', 's2'],
    });
    logApiResponse({
      model: 'gemini-3.5-flash-lite',
      op: 'translateBatch',
      status: 429,
      rpm: 12,
      latencyMs: 320,
      rateLimited: true,
    });
    logRetryEvent({
      model: 'gemini-3.5-flash-lite',
      op: 'translateBatch',
      attempt: 1,
      maxAttempts: 3,
      waitMs: 3000,
      status: 429,
      isRateLimited: true,
      reason: 'API 請求過於頻繁 (429)',
    });

    expect(debugSpy).toHaveBeenCalledTimes(2);
    expect(warnSpy).toHaveBeenCalledTimes(2);
    expect(warnSpy.mock.calls[0]?.[0]).toContain('[FlashNote][API]');
    expect(warnSpy.mock.calls[0]?.[0]).toContain('status=429');
  });
});

describe('French (fr-FR) Input Language Support', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('resolves BCP-47 code, label, and persists fr-FR in app settings', () => {
    expect(resolveBcp47LanguageCodes('fr-FR')).toEqual(['fr-FR']);
    expect(getInputLanguageLabel('fr-FR')).toBe('法文 (FR)');

    saveAppSettings({
      apiKey: 'AIzaTestKey',
      inputLanguage: 'fr-FR',
      targetLanguage: '繁體中文',
      customVocabulary: '',
      transcriptionMode: 'live',
      vadEnabled: true,
    });
    expect(loadAppSettings().inputLanguage).toBe('fr-FR');
  });

  it('injects French source hint in translateUtteranceFast and detects French echoes', async () => {
    const systemInstructions: string[] = [];
    const mockClient = {
      models: {
        generateContent: async (req: {
          contents: string;
          config?: { systemInstruction?: string };
        }) => {
          systemInstructions.push(req.config?.systemInstruction ?? '');
          return { text: '這是法文語句的繁體中文翻譯。' };
        },
      },
    } as unknown as GoogleGenAI;

    const frenchText = 'Bonjour, nous allons commencer la réunion maintenant.';
    await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: frenchText,
      inputLanguage: 'fr-FR',
      targetLanguage: '繁體中文',
      recentContext: [],
      clientFactory: () => mockClient,
    });

    expect(systemInstructions[0]).toContain('法文 (Français)');
    expect(
      needsTranslationRepair(frenchText, frenchText, '繁體中文', 'fr-FR')
    ).toBe(true);
    expect(
      needsTranslationRepair(frenchText, frenchText, 'English', 'fr-FR')
    ).toBe(true);
  });
});
