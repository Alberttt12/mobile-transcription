import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { MobileAudioCapture } from '../services/audioCapture';
import {
  ParallelTranslationQueue,
  streamFollowUpAnswer,
  streamStructuredSummary,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { PwaUpdateGuard } from '../services/pwaUpdateGuard';
import { normalizeLoadedSegments } from '../services/storage';
import type { TranscriptSegment } from '../types/recording';

describe('Category 1 Reliability & Data-Loss Prevention', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('PwaUpdateGuard reloads immediately when unblocked, defers when blocked, and applies pending update once', () => {
    let reloads = 0;
    const guard = new PwaUpdateGuard(() => {
      reloads++;
    });

    const listener = vi.fn();
    const unsubscribe = guard.subscribe(listener);

    // First-ever SW claim without prior controller must never reload
    expect(guard.handleControllerChange(false)).toBe(false);
    expect(reloads).toBe(0);
    expect(guard.isUpdateAvailable()).toBe(false);

    // Deferred when blocked during active recording or unpersisted session
    guard.setAutoReloadBlocked(true);
    expect(guard.handleControllerChange(true)).toBe(false);
    expect(reloads).toBe(0);
    expect(guard.isUpdateAvailable()).toBe(true);
    expect(listener).toHaveBeenCalledTimes(1);

    // Explicit user action applies pending update once (idempotent)
    expect(guard.applyPendingUpdate()).toBe(true);
    expect(reloads).toBe(1);
    expect(guard.isUpdateAvailable()).toBe(false);
    expect(guard.applyPendingUpdate()).toBe(false);
    expect(guard.handleControllerChange(true)).toBe(false);
    expect(reloads).toBe(1);

    unsubscribe();

    // Unblocked guard reloads immediately on controllerchange
    let directReloads = 0;
    const unblockedGuard = new PwaUpdateGuard(() => {
      directReloads++;
    });
    expect(unblockedGuard.handleControllerChange(true)).toBe(true);
    expect(directReloads).toBe(1);
  });

  it('ParallelTranslationQueue.clear() drops queued unstarted tasks while letting in-flight tasks finish cleanly', async () => {
    const queue = new ParallelTranslationQueue(2);
    const executed: number[] = [];
    let releaseInFlight!: () => void;
    const gatePromise = new Promise<void>((resolve) => {
      releaseInFlight = resolve;
    });

    queue.enqueue(async () => {
      executed.push(1);
      await gatePromise;
    });
    queue.enqueue(async () => {
      executed.push(2);
      await gatePromise;
    });
    queue.enqueue(async () => {
      executed.push(3);
    });
    queue.enqueue(async () => {
      executed.push(4);
    });

    // Tasks 1 & 2 started immediately; tasks 3 & 4 remain queued
    expect(executed).toEqual([1, 2]);
    expect(queue.pendingCount).toBe(4);

    queue.clear();
    expect(queue.pendingCount).toBe(2);

    releaseInFlight();
    await queue.waitForIdle(1000);
    expect(executed).toEqual([1, 2]);
    expect(queue.pendingCount).toBe(0);
  });

  it('streamStructuredSummary & streamFollowUpAnswer abort mid-stream and during 503 retry backoff without extra chunks or retries', async () => {
    const segment: TranscriptSegment = {
      id: 'seg-1',
      timestampMs: 0,
      formattedTime: '00:00',
      verbatimText: 'Hello world',
      translatedText: '你好世界',
      translationStatus: 'done',
    };

    // 1. Mid-stream abort on summary
    const summaryController = new AbortController();
    const summaryChunks: string[] = [];
    const midStreamSummaryClient = {
      models: {
        generateContentStream: async () => {
          async function* gen() {
            yield { text: '第一部分' };
            summaryController.abort();
            yield { text: '不應送出' };
          }
          return gen();
        },
      },
    } as unknown as GoogleGenAI;

    await expect(
      streamStructuredSummary({
        apiKey: 'test-key',
        segments: [segment],
        signal: summaryController.signal,
        onChunk: (partial) => summaryChunks.push(partial),
        clientFactory: () => midStreamSummaryClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(summaryChunks).toEqual(['第一部分']);

    // 2. Abort during 503 retry backoff on summary (must exit immediately without waiting 800ms or retrying)
    let summaryRetryCalls = 0;
    const backoffSummaryController = new AbortController();
    const backoffSummaryClient = {
      models: {
        generateContentStream: async () => {
          summaryRetryCalls++;
          setTimeout(() => backoffSummaryController.abort(), 15);
          const err = new Error('503 Service Unavailable') as Error & { status: number };
          err.status = 503;
          throw err;
        },
      },
    } as unknown as GoogleGenAI;

    const t0 = performance.now();
    await expect(
      streamStructuredSummary({
        apiKey: 'test-key',
        segments: [segment],
        signal: backoffSummaryController.signal,
        onChunk: () => {},
        clientFactory: () => backoffSummaryClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(summaryRetryCalls).toBe(1);
    expect(performance.now() - t0).toBeLessThan(300);

    // 3. Mid-stream abort on follow-up Q&A
    const qaController = new AbortController();
    const qaChunks: string[] = [];
    const midStreamQaClient = {
      models: {
        generateContentStream: async () => {
          async function* gen() {
            yield { text: '回答開頭' };
            qaController.abort();
            yield { text: '應被中止' };
          }
          return gen();
        },
      },
    } as unknown as GoogleGenAI;

    await expect(
      streamFollowUpAnswer({
        apiKey: 'test-key',
        segments: [segment],
        summaryMarkdown: '### 💡 主要重點\n- 測試',
        chatHistory: [],
        question: '重點？',
        signal: qaController.signal,
        onChunk: (partial) => qaChunks.push(partial),
        clientFactory: () => midStreamQaClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(qaChunks).toEqual(['回答開頭']);

    // 4. Abort during 503 retry backoff on follow-up Q&A
    let qaRetryCalls = 0;
    const backoffQaController = new AbortController();
    const backoffQaClient = {
      models: {
        generateContentStream: async () => {
          qaRetryCalls++;
          setTimeout(() => backoffQaController.abort(), 15);
          const err = new Error('429 Too Many Requests') as Error & { status: number };
          err.status = 429;
          throw err;
        },
      },
    } as unknown as GoogleGenAI;

    const t1 = performance.now();
    await expect(
      streamFollowUpAnswer({
        apiKey: 'test-key',
        segments: [segment],
        summaryMarkdown: '### 💡 主要重點\n- 測試',
        chatHistory: [],
        question: '重點？',
        signal: backoffQaController.signal,
        onChunk: () => {},
        clientFactory: () => backoffQaClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(qaRetryCalls).toBe(1);
    expect(performance.now() - t1).toBeLessThan(300);
  });

  it('MobileAudioCapture cleans up late-resolved MediaStream & AudioContext when stop() is called during startup', async () => {
    const audioCtxClose = vi.fn(async () => {});
    const trackStop = vi.fn();
    let resolveGetUserMedia!: (stream: MediaStream) => void;

    class MockAudioContext {
      state: AudioContextState = 'running';
      destination = {} as AudioDestinationNode;
      resume = vi.fn(async () => {});
      close = audioCtxClose;
      createMediaStreamSource = vi.fn(() => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createGain = vi.fn(() => ({
        gain: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createScriptProcessor = vi.fn(() => ({
        onaudioprocess: null,
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
    }

    vi.stubGlobal('AudioContext', MockAudioContext);
    vi.stubGlobal('navigator', {
      mediaDevices: {
        getUserMedia: () =>
          new Promise<MediaStream>((resolve) => {
            resolveGetUserMedia = resolve;
          }),
      },
    });

    const onChunk = vi.fn();
    const capture = new MobileAudioCapture();
    const startPromise = capture.start(onChunk);

    // User cancels before getUserMedia resolves
    await capture.stop();

    const mockStream = {
      getTracks: () => [{ stop: trackStop }],
    } as unknown as MediaStream;
    resolveGetUserMedia(mockStream);

    await startPromise;
    expect(trackStop).toHaveBeenCalledTimes(1);
    expect(audioCtxClose).toHaveBeenCalled();
    expect(onChunk).not.toHaveBeenCalled();
  });

  it('GeminiLiveTranscriber closes late-resolved session and ignores stray frames when close() is called while connect() is pending', async () => {
    let resolveConnect!: (session: Session) => void;
    let capturedCallbacks: LiveCallbacks | undefined;
    const sessionClose = vi.fn();

    const mockClient = {
      live: {
        connect: (params: { callbacks: LiveCallbacks }) => {
          capturedCallbacks = params.callbacks;
          return new Promise<Session>((resolve) => {
            resolveConnect = resolve;
          });
        },
      },
    } as unknown as GoogleGenAI;

    const onSetupReady = vi.fn();
    const onError = vi.fn();
    const onInterimTranscript = vi.fn();
    const onFinalSegment = vi.fn();

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady,
        onInterimTranscript,
        onFinalSegment,
        onError,
      },
    });

    const connectPromise = transcriber.connect();

    // Cancel while live.connect() is still pending
    transcriber.close();
    await connectPromise;

    expect(onSetupReady).not.toHaveBeenCalled();
    expect(onError).not.toHaveBeenCalled();

    // Late session resolves after close()
    const lateSession = {
      setupComplete: { sessionId: 'late-sess' },
      sendRealtimeInput: vi.fn(),
      close: sessionClose,
    } as unknown as Session;
    resolveConnect(lateSession);
    await Promise.resolve();
    await Promise.resolve();

    expect(sessionClose).toHaveBeenCalledTimes(1);

    // Stray frames arriving after close() must be ignored
    capturedCallbacks?.onmessage({
      serverContent: {
        interimInputTranscription: { text: 'late interim' },
        inputTranscription: { text: 'late final' },
      },
    } as unknown as LiveServerMessage);

    expect(onInterimTranscript).not.toHaveBeenCalled();
    expect(onFinalSegment).not.toHaveBeenCalled();
  });

  it('normalizeLoadedSegments turns orphaned pending and empty-done segments into retryable error state', () => {
    const input: TranscriptSegment[] = [
      {
        id: '1',
        timestampMs: 0,
        formattedTime: '00:00',
        verbatimText: 'Pending segment',
        translatedText: '',
        translationStatus: 'pending',
      },
      {
        id: '2',
        timestampMs: 1000,
        formattedTime: '00:01',
        verbatimText: 'Empty done segment',
        translatedText: '   ',
        translationStatus: 'done',
      },
      {
        id: '3',
        timestampMs: 2000,
        formattedTime: '00:02',
        verbatimText: 'Valid done segment',
        translatedText: '已完成的翻譯',
        translationStatus: 'done',
      },
      {
        id: '4',
        timestampMs: 3000,
        formattedTime: '00:03',
        verbatimText: 'Existing error segment',
        translatedText: '',
        translationStatus: 'error',
      },
    ];

    const normalized = normalizeLoadedSegments(input);
    expect(normalized[0].translationStatus).toBe('error');
    expect(normalized[1].translationStatus).toBe('error');
    expect(normalized[2]).toEqual(input[2]);
    expect(normalized[3]).toEqual(input[3]);
  });
});
