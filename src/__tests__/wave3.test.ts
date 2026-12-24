import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { MobileAudioCapture } from '../services/audioCapture';
import {
  inferAudioMimeType,
  mixToMonoFloat32,
  slicePcm16IntoImportChunks,
} from '../services/audioImport';
import {
  streamFollowUpAnswer,
  transcribeWavFallbackFast,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { UsageMonitorStore } from '../services/usageMonitor';
import { LiveVadStreamGate } from '../services/vadEngine';
import type {
  ChatMessage,
  RecordingSessionRecord,
  TranscriptSegment,
} from '../types/recording';
import { buildMarkdownReport } from '../utils/exportShare';

function makeSegment(
  id: string,
  verbatimText: string,
  overrides?: Partial<TranscriptSegment>
): TranscriptSegment {
  return {
    id,
    timestampMs: 0,
    formattedTime: '00:00',
    verbatimText,
    translatedText: '測試譯文',
    translationStatus: 'done',
    ...overrides,
  };
}

describe('Wave 3: Pause / Resume in MobileAudioCapture & LiveVadStreamGate', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('MobileAudioCapture.pause() and resume() toggle tracks, suspend/resume context, ignore frames, and suppress interruptions while paused', async () => {
    const mockTrack = {
      enabled: true,
      readyState: 'live',
      stop: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    };
    const mockStream = {
      getTracks: () => [mockTrack],
      getAudioTracks: () => [mockTrack],
    };

    const processorRef: {
      current: {
        onaudioprocess:
          | ((e: { inputBuffer: { getChannelData: () => Float32Array } }) => void)
          | null;
      } | null;
    } = { current: null };

    const stateListeners: Array<() => void> = [];
    const mockAudioContext = {
      sampleRate: 16000,
      state: 'running' as AudioContextState,
      destination: {},
      audioWorklet: undefined,
      createMediaStreamSource: () => ({ connect: vi.fn(), disconnect: vi.fn() }),
      createGain: () => ({
        gain: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      }),
      createScriptProcessor: () => {
        const proc = {
          onaudioprocess: null,
          connect: vi.fn(),
          disconnect: vi.fn(),
        };
        processorRef.current = proc;
        return proc;
      },
      addEventListener: vi.fn((evt: string, fn: () => void) => {
        if (evt === 'statechange') stateListeners.push(fn);
      }),
      removeEventListener: vi.fn(),
      resume: vi.fn(async () => {
        mockAudioContext.state = 'running';
      }),
      suspend: vi.fn(async () => {
        mockAudioContext.state = 'suspended';
        for (const fn of stateListeners) fn();
      }),
      close: vi.fn(async () => {
        mockAudioContext.state = 'closed';
      }),
    };

    vi.stubGlobal('AudioContext', function MockAudioContext() {
      return mockAudioContext;
    });
    vi.stubGlobal('navigator', {
      mediaDevices: {
        getUserMedia: vi.fn(async () => mockStream),
      },
    });

    const capture = new MobileAudioCapture();
    const receivedChunks: number[] = [];
    const interruptions: string[] = [];

    await capture.start(
      (chunk) => receivedChunks.push(chunk.rms),
      undefined,
      {
        onInterruption: (event) => interruptions.push(event.kind),
      }
    );

    const loudFrame = new Float32Array(1600).fill(0.25);
    processorRef.current?.onaudioprocess?.({
      inputBuffer: { getChannelData: () => loudFrame },
    });
    expect(receivedChunks.length).toBe(1);

    await capture.pause();
    expect(mockTrack.enabled).toBe(false);
    expect(mockAudioContext.suspend).toHaveBeenCalledTimes(1);
    expect(interruptions).toEqual([]);

    // Frames arriving while paused must be ignored
    processorRef.current?.onaudioprocess?.({
      inputBuffer: { getChannelData: () => loudFrame },
    });
    expect(receivedChunks.length).toBe(1);

    await capture.resume();
    expect(mockTrack.enabled).toBe(true);
    expect(mockAudioContext.resume).toHaveBeenCalledTimes(1);

    processorRef.current?.onaudioprocess?.({
      inputBuffer: { getChannelData: () => loudFrame },
    });
    expect(receivedChunks.length).toBe(2);

    await capture.stop();
  });

  it('LiveVadStreamGate.pause() clears transient buffers and speaking state while keeping cumulative savings stats', () => {
    const forwarded: string[] = [];
    const gate = new LiveVadStreamGate({
      preRollChunks: 3,
      onForwardChunk: (b64) => forwarded.push(b64),
      onSilencePause: () => {},
    });

    // 4 silent chunks -> skipped (saved)
    for (let i = 0; i < 4; i++) {
      gate.processChunk({ base64Pcm: `sil-${i}`, rms: 0.002 });
    }
    // 2 loud chunks -> triggers speaking and flushes pre-roll (3 + 2 = 5 forwarded)
    gate.processChunk({ base64Pcm: 'sp-1', rms: 0.2 });
    gate.processChunk({ base64Pcm: 'sp-2', rms: 0.2 });

    const beforePause = gate.getStats();
    expect(beforePause.isSpeaking).toBe(true);
    expect(beforePause.totalChunks).toBe(6);
    expect(beforePause.forwardedChunks).toBe(5);

    gate.pause();
    const afterPause = gate.getStats();
    expect(afterPause.isSpeaking).toBe(false);
    expect(afterPause.totalChunks).toBe(beforePause.totalChunks);
    expect(afterPause.forwardedChunks).toBe(beforePause.forwardedChunks);
    expect(afterPause.savedPercent).toBe(beforePause.savedPercent);
  });
});

describe('Wave 3: Audio File Import Helpers & Custom MIME Type', () => {
  it('mixToMonoFloat32 averages multiple channels accurately', () => {
    const monoSingle = mixToMonoFloat32([new Float32Array([0.5, -0.5])]);
    expect(Array.from(monoSingle)).toEqual([0.5, -0.5]);

    const mixed = mixToMonoFloat32([
      new Float32Array([0.8, -0.4]),
      new Float32Array([0.2, 0.4]),
    ]);
    expect(mixed[0]).toBeCloseTo(0.5, 5);
    expect(mixed[1]).toBeCloseTo(0.0, 5);
    expect(mixToMonoFloat32([])).toHaveLength(0);
  });

  it('inferAudioMimeType prefers explicit audio/* File.type and falls back by extension', () => {
    expect(inferAudioMimeType('clip.bin', 'audio/ogg; codecs=opus')).toBe(
      'audio/ogg; codecs=opus'
    );
    expect(inferAudioMimeType('lecture.mp3')).toBe('audio/mpeg');
    expect(inferAudioMimeType('meeting.m4a')).toBe('audio/mp4');
    expect(inferAudioMimeType('memo.wav')).toBe('audio/wav');
    expect(inferAudioMimeType('voice.webm')).toBe('audio/webm');
    expect(inferAudioMimeType('audio.flac')).toBe('audio/flac');
    expect(inferAudioMimeType('unknown.xyz')).toBe('audio/mp4');
  });

  it('slicePcm16IntoImportChunks returns a single WAV chunk for short audio', () => {
    const sr = 16000;
    const pcm = new Int16Array(sr * 10).fill(1000);
    const chunks = slicePcm16IntoImportChunks(pcm, sr);
    expect(chunks).toHaveLength(1);
    expect(chunks[0].startOffsetMs).toBe(0);
    expect(chunks[0].durationMs).toBe(10_000);
    expect(chunks[0].mimeType).toBe('audio/wav');
    expect(chunks[0].wavBase64.length).toBeGreaterThan(0);
  });

  it('slicePcm16IntoImportChunks splits 100s audio near silence valley around 42s and skips pure silent trailing slice', () => {
    const sr = 16000;
    const totalSamples = sr * 100;
    const pcm = new Int16Array(totalSamples);

    // Speech-level energy from 0s..41.5s and 42.5s..52s; silence valley at 41.5s..42.5s and pure silence from 55s..100s
    for (let i = 0; i < sr * 41.5; i++) {
      pcm[i] = i % 2 === 0 ? 4000 : -4000;
    }
    for (let i = Math.floor(sr * 42.5); i < sr * 52; i++) {
      pcm[i] = i % 2 === 0 ? 4000 : -4000;
    }

    const chunks = slicePcm16IntoImportChunks(pcm, sr);
    expect(chunks.length).toBe(2);
    // First split should land cleanly inside the 41.5s–42.5s valley
    expect(chunks[0].startOffsetMs).toBe(0);
    expect(chunks[0].durationMs).toBeGreaterThanOrEqual(41_500);
    expect(chunks[0].durationMs).toBeLessThanOrEqual(42_600);
    // Second chunk starts right after the valley
    expect(chunks[1].startOffsetMs).toBe(chunks[0].durationMs);
  });

  it('transcribeWavFallbackFast forwards custom mimeType (audio/mpeg)', async () => {
    const generateContent = vi.fn<
      (req: { contents: Array<{ inlineData?: { mimeType: string } }> }) => Promise<{
        text: string;
      }>
    >(async () => ({
      text: 'Hello from MP3.',
    }));
    const mockClient = {
      models: { generateContent },
    } as unknown as GoogleGenAI;

    const text = await transcribeWavFallbackFast({
      apiKey: 'test-key',
      wavBase64: 'AAA=',
      mimeType: 'audio/mpeg',
      clientFactory: () => mockClient,
    });

    expect(text).toBe('Hello from MP3.');
    expect(generateContent).toHaveBeenCalledTimes(1);
    const callArg = generateContent.mock.calls[0]?.[0];
    expect(callArg?.contents[0].inlineData?.mimeType).toBe('audio/mpeg');
  });
});

describe('Wave 3: Per-Session Cost Delta Subscription & Export Report', () => {
  it('UsageMonitorStore.subscribeDelta emits incremental USD cost and supports unsubscribe', () => {
    const store = new UsageMonitorStore();
    store.resetUsageLedger();
    const received: number[] = [];
    const unsubscribe = store.subscribeDelta((_delta, costUsd) => {
      received.push(costUsd);
    });

    store.recordUsage({
      model: 'gemini-3.5-flash-lite',
      inputTokens: 1_000_000,
      outputTokens: 0,
    });
    expect(received).toHaveLength(1);
    expect(received[0]).toBeGreaterThan(0);

    unsubscribe();
    store.recordUsage({
      model: 'gemini-3.5-flash-lite',
      inputTokens: 500_000,
      outputTokens: 0,
    });
    expect(received).toHaveLength(1);
  });

  it('buildMarkdownReport outputs estimated USD cost and skips audioRetryPending placeholder segments', () => {
    const record: RecordingSessionRecord = {
      id: 'rec-1',
      title: 'Weekly Sync',
      customTitle: 'Weekly Sync',
      createdAt: Date.UTC(2026, 11, 23, 12, 0, 0),
      durationMs: 90_000,
      inputLanguage: 'en-US',
      transcriptionMode: 'eco',
      targetLanguage: '繁體中文',
      estimatedCostUsd: 0.0123,
      segments: [
        makeSegment('s1', 'First valid line.', { translatedText: '第一句。' }),
        makeSegment('s2', '(待重試)', {
          audioRetryPending: true,
          translatedText: '',
        }),
        makeSegment('s3', 'Second valid line.', {
          translatedText: '第二句。',
          formattedTime: '00:15',
        }),
      ],
      summaryMarkdown: '### 重點\n- 測試摘要',
      chatMessages: [],
    };

    const md = buildMarkdownReport(record);
    expect(md).toContain('本次預估費用：');
    expect(md).toContain('$0.0123 USD');
    expect(md).toContain('First valid line.');
    expect(md).toContain('Second valid line.');
    expect(md).not.toContain('(待重試)');
  });
});

describe('Wave 3: Follow-up Q&A Error History Filtering', () => {
  it('streamFollowUpAnswer strips chatHistory items flagged with isError: true', async () => {
    const generateContentStream = vi.fn<
      (req: { contents: string }) => Promise<AsyncIterable<{ text: string }>>
    >(async () => ({
      async *[Symbol.asyncIterator]() {
        yield { text: '好的，這份會議的主要決議如下。' };
      },
    }));
    const mockClient = {
      models: { generateContentStream },
    } as unknown as GoogleGenAI;

    const chatHistory: ChatMessage[] = [
      { id: 'u1', role: 'user', content: '上一題問題', createdAt: 1 },
      { id: 'a1', role: 'assistant', content: '上一題成功回答', createdAt: 2 },
      { id: 'u2', role: 'user', content: '失敗那題的問題', createdAt: 3 },
      {
        id: 'a2',
        role: 'assistant',
        content: '追問失敗：API Error 500',
        createdAt: 4,
        isError: true,
      },
    ];

    const answer = await streamFollowUpAnswer({
      apiKey: 'test-key',
      segments: [makeSegment('s1', 'We agreed to ship Friday.')],
      summaryMarkdown: '### 重點\n- 週五上線',
      chatHistory,
      question: '還有其他待辦嗎？',
      targetLanguage: '繁體中文',
      onChunk: () => {},
      clientFactory: () => mockClient,
    });

    expect(answer).toContain('主要決議');
    const callArg = generateContentStream.mock.calls[0]?.[0];
    expect(typeof callArg?.contents).toBe('string');
    expect(callArg?.contents).toContain('上一題成功回答');
    expect(callArg?.contents).not.toContain('追問失敗：API Error 500');
  });
});

describe('Wave 3: GeminiLiveTranscriber Pause / Resume Safety', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  function createFakeLiveHarness() {
    const callbacksList: LiveCallbacks[] = [];
    const sessions: Array<{
      sendRealtimeInput: ReturnType<typeof vi.fn>;
      close: ReturnType<typeof vi.fn>;
    }> = [];
    const connectSpy = vi.fn(async (params: { callbacks: LiveCallbacks }) => {
      callbacksList.push(params.callbacks);
      const fakeSession = {
        sendRealtimeInput: vi.fn(),
        close: vi.fn(),
      };
      sessions.push(fakeSession);
      queueMicrotask(() => {
        params.callbacks.onmessage({
          setupComplete: {},
        } as unknown as LiveServerMessage);
      });
      return fakeSession as unknown as Session;
    });
    const client = {
      live: { connect: connectSpy },
    } as unknown as GoogleGenAI;

    return { callbacksList, sessions, connectSpy, client };
  }

  it('suppresses rotation and onclose reconnect while paused, then reconnects on resume()', async () => {
    vi.useFakeTimers();
    const { callbacksList, sessions, connectSpy, client } = createFakeLiveHarness();
    const onReconnected = vi.fn();
    const onError = vi.fn();

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      rotateIntervalMs: 1000,
      rotateSoftWindowMs: 0,
      clientFactory: () => client,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onReconnected,
        onError,
      },
    });

    await transcriber.connect();
    expect(connectSpy).toHaveBeenCalledTimes(1);

    transcriber.pause();
    expect(sessions[0].sendRealtimeInput).toHaveBeenCalledWith({
      audioStreamEnd: true,
    });

    // Proactive rotation timer must not fire while paused
    await vi.advanceTimersByTimeAsync(2500);
    expect(connectSpy).toHaveBeenCalledTimes(1);

    // Server closing while paused must not trigger background auto-reconnect or error
    callbacksList[0].onclose?.({ reason: 'idle timeout' } as CloseEvent);
    await vi.advanceTimersByTimeAsync(1500);
    expect(connectSpy).toHaveBeenCalledTimes(1);
    expect(onError).not.toHaveBeenCalled();

    // Resuming reconnects a fresh session cleanly and notifies onReconnected
    await transcriber.resume();
    expect(connectSpy).toHaveBeenCalledTimes(2);
    expect(onReconnected).toHaveBeenCalledTimes(1);

    transcriber.close();
  });

  it('reuses existing open session on resume() without reconnecting and re-arms proactive rotation', async () => {
    vi.useFakeTimers();
    const { connectSpy, client } = createFakeLiveHarness();
    const onReconnected = vi.fn();

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      rotateIntervalMs: 1000,
      rotateSoftWindowMs: 0,
      clientFactory: () => client,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onReconnected,
        onError: () => {},
      },
    });

    await transcriber.connect();
    expect(connectSpy).toHaveBeenCalledTimes(1);

    transcriber.pause();
    await vi.advanceTimersByTimeAsync(2500);
    expect(connectSpy).toHaveBeenCalledTimes(1);

    await transcriber.resume();
    // Same socket stayed healthy -> no redundant reconnect on resume
    expect(connectSpy).toHaveBeenCalledTimes(1);
    expect(onReconnected).not.toHaveBeenCalled();

    // Proactive rotation is re-armed and fires after rotateIntervalMs
    await vi.advanceTimersByTimeAsync(1050);
    expect(connectSpy).toHaveBeenCalledTimes(2);

    transcriber.close();
  });
});

