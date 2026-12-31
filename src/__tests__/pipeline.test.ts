import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import {
  EndSensitivity,
  ThinkingLevel,
  type GoogleGenAI,
  type LiveCallbacks,
  type LiveServerMessage,
  type Session,
} from '@google/genai';
import {
  encodePcmChunksToWavBase64,
  PreConnectRingBuffer,
} from '../services/audioCapture';
import {
  BATCH_TRANSCRIBE_MODEL,
  FAST_TEXT_MODEL,
  formatTranslationErrorHint,
  isTransientError,
  needsTranslationRepair,
  ParallelTranslationQueue,
  parseEcoUtteranceJson,
  streamFollowUpAnswer,
  streamStructuredSummary,
  SUMMARY_AND_QA_MODEL,
  SUMMARY_PROMPT,
  transcribeAndTranslateWavEco,
  translateUtteranceFast,
  trimBoundaryOverlap,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import {
  clearAllSessionRecords,
  deleteSessionRecord,
  listSessionRecords,
  loadAppSettings,
  resetDbConnectionForTests,
  saveSessionRecord,
} from '../services/storage';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import {
  resolveBcp47LanguageCodes,
  type RecordingSessionRecord,
} from '../types/recording';
import { buildMarkdownReport } from '../utils/exportShare';
import {
  downsampleTo16kInt16,
  formatElapsedTimestamp,
  int16ToBase64,
} from '../utils/pcmUtils';

describe('PCM 16kHz Audio Pipeline & Timestamp Utilities', () => {
  it('downsamples 48kHz Float32 audio (100ms = 4800 frames) to 16kHz Int16 (1600 frames) without overflow', () => {
    const input = new Float32Array(4800);
    for (let i = 0; i < input.length; i++) {
      input[i] = Math.sin((2 * Math.PI * 440 * i) / 48000);
    }
    input[0] = 1.6; // Test positive clipping guard
    input[3] = -1.8; // Test negative clipping guard

    const { pcm16, rms } = downsampleTo16kInt16(input, 48000, 16000);
    expect(pcm16.length).toBe(1600);
    expect(rms).toBeGreaterThan(0.5);
    expect(rms).toBeLessThanOrEqual(1);

    const b64 = int16ToBase64(pcm16);
    const binary = atob(b64);
    expect(binary.length).toBe(1600 * 2); // 16-bit = 2 bytes per sample
  });

  it('formats elapsed timestamps accurately for short memos and 1-hour+ meetings', () => {
    expect(formatElapsedTimestamp(0)).toBe('00:00');
    expect(formatElapsedTimestamp(65_400)).toBe('01:05');
    expect(formatElapsedTimestamp(3_661_000)).toBe('01:01:01');
  });
});

describe('PreConnectRingBuffer (Zero First-Syllable Clipping)', () => {
  it('buffers 0ms chunks in FIFO order and flushes immediately once WebSocket setupComplete attaches consumer', () => {
    const buffer = new PreConnectRingBuffer<string>(4);
    buffer.push('c1');
    buffer.push('c2');
    buffer.push('c3');
    buffer.push('c4');
    buffer.push('c5'); // Should evict oldest c1 when bounded at 4

    expect(buffer.bufferedCount).toBe(4);

    const delivered: string[] = [];
    buffer.attachConsumerAndFlush((item) => delivered.push(item));
    expect(delivered).toEqual(['c2', 'c3', 'c4', 'c5']);
    expect(buffer.bufferedCount).toBe(0);

    // Subsequent chunks bypass buffer with zero latency
    buffer.push('c6');
    expect(delivered).toEqual(['c2', 'c3', 'c4', 'c5', 'c6']);
  });
});

describe('GeminiLiveTranscriber (<700ms Fast Finalization & 10-Min Proactive Rotation)', () => {
  function createMockGenAIClient() {
    const capturedCallbacks: LiveCallbacks[] = [];
    const sentInputs: Array<unknown> = [];

    const mockClient = {
      live: {
        connect: async (params: { callbacks: LiveCallbacks }) => {
          capturedCallbacks.push(params.callbacks);
          const session = {
            sendRealtimeInput: (payload: unknown) => {
              sentInputs.push(payload);
            },
            close: () => {},
          } as unknown as Session;

          queueMicrotask(() => {
            params.callbacks.onopen?.();
            params.callbacks.onmessage({
              setupComplete: { sessionId: `sess-${capturedCallbacks.length}` },
            } as unknown as LiveServerMessage);
          });

          return session;
        },
      },
    } as unknown as GoogleGenAI;

    return { mockClient, capturedCallbacks, sentInputs };
  }

  it('waits for setupComplete, streams PCM, emits interim/final segments, and drains within 750ms even on silent stop', async () => {
    const { mockClient, capturedCallbacks, sentInputs } = createMockGenAIClient();
    const finals: string[] = [];
    const interims: string[] = [];
    let setupReady = false;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      customVocabulary: ['Antigravity', 'FlashNote'],
      finalFlushMaxWaitMs: 700,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {
          setupReady = true;
        },
        onInterimTranscript: (t) => interims.push(t),
        onFinalSegment: (t) => finals.push(t),
        onError: () => {},
      },
    });

    await transcriber.connect();
    expect(setupReady).toBe(true);

    transcriber.sendPcmChunk('AAAA');
    expect(sentInputs).toHaveLength(1);

    // Simulate interim + finalized utterance + uncommitted trailing interim before Stop
    const cb = capturedCallbacks[0];
    cb.onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Hello team' },
      },
    } as unknown as LiveServerMessage);

    cb.onmessage({
      serverContent: {
        inputTranscription: { text: 'Hello team, welcome to the sprint review.', languageCode: 'en-US' },
      },
    } as unknown as LiveServerMessage);

    cb.onmessage({
      serverContent: {
        interimInputTranscription: { text: 'trailing unspoken flush' },
      },
    } as unknown as LiveServerMessage);

    const t0 = performance.now();
    await transcriber.stopAndFlush();
    const elapsed = performance.now() - t0;

    // Must send audioStreamEnd: true and finish well under 1 second even when server sends nothing after stop
    expect(sentInputs).toContainEqual({ audioStreamEnd: true });
    expect(elapsed).toBeLessThan(850);
    // Uncommitted trailing interim must be promoted so final words are never dropped
    expect(finals).toEqual([
      'Hello team, welcome to the sprint review.',
      'trailing unspoken flush',
    ]);
    expect(interims.length).toBeGreaterThan(0);
  });

  it('resolves connect() immediately without deadlock when @google/genai v3.8 fires onmessage(setupComplete) synchronously BEFORE returning session', async () => {
    let setupReady = false;
    const realSdkBehaviorMock = {
      live: {
        connect: async (params: { callbacks: LiveCallbacks }) => {
          const session = {
            setupComplete: { sessionId: 'sync-sess' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          // Replicate exact @google/genai v3.8.0 order: await internal promise -> fire onmessage(setupComplete) -> return session
          await Promise.resolve();
          params.callbacks.onmessage({
            setupComplete: { sessionId: 'sync-sess' },
          } as unknown as LiveServerMessage);
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      clientFactory: () => realSdkBehaviorMock,
      callbacks: {
        onSetupReady: () => {
          setupReady = true;
        },
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    const t0 = performance.now();
    await transcriber.connect();
    expect(performance.now() - t0).toBeLessThan(100);
    expect(setupReady).toBe(true);
    transcriber.close();
  });

  it('encodes valid 16kHz 16-bit mono RIFF WAV Base64 for short-clip fallback', () => {
    const chunk1 = new Int16Array([100, -100, 200, -200]);
    const chunk2 = new Int16Array([300, -300]);
    const b64 = encodePcmChunksToWavBase64([chunk1, chunk2], 16000);
    const raw = atob(b64);
    expect(raw.length).toBe(44 + 6 * 2);
    expect(raw.slice(0, 4)).toBe('RIFF');
    expect(raw.slice(8, 12)).toBe('WAVE');
    expect(raw.slice(36, 40)).toBe('data');
  });

  it('proactively hot-swaps Live WebSocket before 10-minute session cap without dropping audio', async () => {
    const { mockClient, capturedCallbacks } = createMockGenAIClient();
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      rotateIntervalMs: 60, // Fast rotation trigger for unit test
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    await transcriber.connect();
    expect(capturedCallbacks.length).toBe(1);

    await new Promise((r) => setTimeout(r, 110));
    expect(capturedCallbacks.length).toBeGreaterThanOrEqual(2);
    transcriber.close();
  });
});

describe('ParallelTranslationQueue (Bounded Concurrency = 3)', () => {
  it('limits concurrent requests to 3 and resolves waitForIdle promptly once all utterances finish', async () => {
    const queue = new ParallelTranslationQueue(3);
    let active = 0;
    let peakActive = 0;
    const completed: number[] = [];

    for (let i = 1; i <= 7; i++) {
      queue.enqueue(async () => {
        active++;
        peakActive = Math.max(peakActive, active);
        await new Promise((r) => setTimeout(r, 25));
        completed.push(i);
        active--;
      });
    }

    await queue.waitForIdle(1000);
    expect(peakActive).toBeLessThanOrEqual(3);
    expect(completed).toHaveLength(7);
  });
});

describe('Pure-Text IndexedDB Storage & Markdown Export', () => {
  beforeEach(async () => {
    resetDbConnectionForTests();
    await clearAllSessionRecords();
  });

  it('persists, lists newest-first, exports Markdown, and deletes pure-text recording records', async () => {
    const rec1: RecordingSessionRecord = {
      id: 'rec-1',
      title: '產品週會重點',
      createdAt: 1700000001000,
      durationMs: 125_000,
      targetLanguage: '繁體中文',
      segments: [
        {
          id: 's1',
          timestampMs: 2000,
          formattedTime: '00:02',
          verbatimText: 'We will ship v2 next Tuesday.',
          translatedText: '我們將在下週二發佈 v2 版本。',
          translationStatus: 'done',
        },
      ],
      summaryMarkdown: '### 💡 主要重點\n- 下週二發佈 v2 版本。',
      chatMessages: [
        { id: 'c1', role: 'user', content: '什麼時候發佈？', createdAt: 1700000002000 },
        { id: 'c2', role: 'assistant', content: '下週二。', createdAt: 1700000003000 },
      ],
      latencyMetrics: {
        stopToTranscriptMs: 210,
        stopToCompleteMs: 1640,
      },
    };

    const rec2: RecordingSessionRecord = {
      ...rec1,
      id: 'rec-2',
      title: '第二筆靈感',
      createdAt: 1700000099000,
    };

    await saveSessionRecord(rec1);
    await saveSessionRecord(rec2);

    const list = await listSessionRecords();
    expect(list.map((r) => r.id)).toEqual(['rec-2', 'rec-1']);

    const md = buildMarkdownReport(rec1);
    expect(md).toContain('# 產品週會重點');
    expect(md).toContain('極速輸出耗時：1.6 秒');
    expect(md).toContain('**[00:02]** We will ship v2 next Tuesday.');
    expect(md).toContain('> 我們將在下週二發佈 v2 版本。');
    expect(md).toContain('**Gemini**：下週二。');

    await deleteSessionRecord('rec-2');
    const afterDelete = await listSessionRecords();
    expect(afterDelete).toHaveLength(1);
    expect(afterDelete[0].id).toBe('rec-1');
  });

  it('uses unified summary prompt headings without [MM:SS] and migrates legacy settings while preserving apiKey', () => {
    expect(SUMMARY_PROMPT).toContain('### 💡 主要重點');
    expect(SUMMARY_PROMPT).toContain('### 📌 細節整理');
    expect(SUMMARY_PROMPT).toContain('### 🔍 專有名詞');
    expect(SUMMARY_PROMPT).not.toContain('[MM:SS]');

    localStorage.clear();
    localStorage.setItem(
      'flashnote_app_settings_v1',
      JSON.stringify({
        apiKey: 'AIzaTestKey123',
        targetLanguage: '繁體中文',
        defaultTemplate: 'meeting',
        customVocabulary: 'Gemini',
      })
    );

    const migrated = loadAppSettings();
    expect(migrated.apiKey).toBe('AIzaTestKey123');
    expect(migrated.inputLanguage).toBe('en-US');
    expect(migrated.transcriptionMode).toBe('live');
    expect(migrated.vadEnabled).toBe(true);
    expect(migrated.customVocabulary).toBe('Gemini');
  });

  it('resolves English and German BCP-47 languageCodes and passes them into GeminiLiveTranscriber setup', async () => {
    expect(resolveBcp47LanguageCodes('en-US')).toEqual(['en-US']);
    expect(resolveBcp47LanguageCodes('de-DE')).toEqual(['de-DE']);
    expect(resolveBcp47LanguageCodes('en-de')).toEqual(['en-US', 'de-DE']);
    expect(resolveBcp47LanguageCodes('auto')).toEqual([]);

    let capturedConfig: Record<string, unknown> | undefined;
    const mockClient = {
      live: {
        connect: async (params: {
          config: Record<string, unknown>;
          callbacks: LiveCallbacks;
        }) => {
          capturedConfig = params.config;
          const session = {
            setupComplete: { sessionId: 'de-sess' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          params.callbacks.onmessage({
            setupComplete: { sessionId: 'de-sess' },
          } as unknown as LiveServerMessage);
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      languageCodes: resolveBcp47LanguageCodes('de-DE'),
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    await transcriber.connect();
    const audioConfig = capturedConfig?.['inputAudioTranscription'] as
      | { languageCodes?: string[] }
      | undefined;
    expect(audioConfig?.languageCodes).toEqual(['de-DE']);
    transcriber.close();
  });
});

describe('Split Model Routing (Flash-Lite Translation vs Gemini Helium Summary & Q&A)', () => {
  it('keeps per-utterance translation on gemini-3.5-flash-lite (MINIMAL) and routes summary + Q&A to gemini-helium (LOW)', async () => {
    expect(FAST_TEXT_MODEL).toBe('gemini-3.5-flash-lite');
    expect(SUMMARY_AND_QA_MODEL).toBe('gemini-helium');

    const generateCalls: Array<{ model: string; config?: Record<string, unknown> }> = [];
    const streamCalls: Array<{ model: string; config?: Record<string, unknown> }> = [];

    const mockClient = {
      models: {
        generateContent: async (req: { model: string; config?: Record<string, unknown> }) => {
          generateCalls.push(req);
          return { text: '翻譯後的繁體中文句子。' };
        },
        generateContentStream: async (req: {
          model: string;
          config?: Record<string, unknown>;
        }) => {
          streamCalls.push(req);
          async function* generator() {
            yield { text: '### 💡 主要重點\n' };
            yield { text: '- Gemini Helium 摘要測試完成。' };
          }
          return generator();
        },
      },
    } as unknown as GoogleGenAI;

    const translated = await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: 'Hello world',
      targetLanguage: '繁體中文',
      recentContext: [],
      clientFactory: () => mockClient,
    });
    expect(translated).toBe('翻譯後的繁體中文句子。');
    expect(generateCalls).toHaveLength(1);
    expect(generateCalls[0].model).toBe('gemini-3.5-flash-lite');
    expect(generateCalls[0].config).toEqual({
      systemInstruction: expect.any(String),
      thinkingConfig: { thinkingLevel: ThinkingLevel.MINIMAL },
    });

    const summaryChunks: string[] = [];
    const summary = await streamStructuredSummary({
      apiKey: 'test-key',
      segments: [
        {
          id: 'seg-1',
          timestampMs: 1000,
          formattedTime: '00:01',
          verbatimText: 'Hello world',
          translatedText: '你好世界',
          translationStatus: 'done',
        },
      ],
      onChunk: (partial) => summaryChunks.push(partial),
      clientFactory: () => mockClient,
    });
    expect(summary).toContain('Gemini Helium 摘要測試完成');
    expect(summaryChunks).toHaveLength(2);
    expect(streamCalls[0].model).toBe('gemini-helium');
    expect(streamCalls[0].config).toEqual({
      systemInstruction: expect.any(String),
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
    });

    const qaChunks: string[] = [];
    const answer = await streamFollowUpAnswer({
      apiKey: 'test-key',
      segments: [
        {
          id: 'seg-1',
          timestampMs: 1000,
          formattedTime: '00:01',
          verbatimText: 'Hello world',
          translatedText: '你好世界',
          translationStatus: 'done',
        },
      ],
      summaryMarkdown: summary,
      chatHistory: [],
      question: '這段講了什麼？',
      onChunk: (partial) => qaChunks.push(partial),
      clientFactory: () => mockClient,
    });
    expect(answer).toContain('Gemini Helium 摘要測試完成');
    expect(qaChunks).toHaveLength(2);
    expect(streamCalls[1].model).toBe('gemini-helium');
    expect(streamCalls[1].config).toEqual({
      systemInstruction: expect.any(String),
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
    });
  });
});

describe('Client-Side VAD Silence Gate & Quota-Saver (Eco) Pipeline', () => {
  it('LiveVadStreamGate drops silent chunks, replays 400ms pre-roll on speech onset, and flushes after 800ms hangover', () => {
    const forwarded: string[] = [];
    let pauseCount = 0;

    const gate = new LiveVadStreamGate({
      preRollChunks: 3,
      hangoverChunks: 4,
      minOnsetRms: 0.03,
      onForwardChunk: (b64) => forwarded.push(b64),
      onSilencePause: () => {
        pauseCount++;
      },
    });

    // 6 silent chunks: only last 3 should remain in pre-roll, 0 forwarded
    for (let i = 1; i <= 6; i++) {
      gate.processChunk({ base64Pcm: `sil-${i}`, rms: 0.008 });
    }
    expect(forwarded).toHaveLength(0);

    // Speech onset! Must replay sil-4, sil-5, sil-6 + v-1, v-2
    gate.processChunk({ base64Pcm: 'v-1', rms: 0.18 });
    gate.processChunk({ base64Pcm: 'v-2', rms: 0.22 });
    expect(forwarded).toEqual(['sil-4', 'sil-5', 'sil-6', 'v-1', 'v-2']);
    expect(gate.getStats().isSpeaking).toBe(true);

    // 4 hangover silent chunks -> forwarded during hangover, then triggers onSilencePause
    for (let i = 1; i <= 4; i++) {
      gate.processChunk({ base64Pcm: `tail-${i}`, rms: 0.005 });
    }
    expect(pauseCount).toBe(1);
    expect(gate.getStats().isSpeaking).toBe(false);

    // Subsequent silence is 100% dropped
    for (let i = 1; i <= 10; i++) {
      gate.processChunk({ base64Pcm: `drop-${i}`, rms: 0.005 });
    }
    expect(forwarded).toHaveLength(9);
    expect(gate.getSavedPercent()).toBeGreaterThanOrEqual(55);
  });

  it('EcoVadSegmenter ignores single-frame clicks, slices spoken sentences at pauses, and flushes trailing speech on stop', () => {
    const emitted: Array<{ wavBase64: string; startOffsetMs: number; durationMs: number }> = [];
    const sampleChunk = new Int16Array(1600);

    const segmenter = new EcoVadSegmenter({
      preRollChunks: 2,
      pauseCutChunks: 4,
      minSpeechActiveChunks: 2,
      minOnsetRms: 0.03,
      onUtteranceWav: (u) => emitted.push(u),
    });

    // Leading silence (500ms)
    for (let i = 1; i <= 5; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.008 }, i * 100);
    }

    // Isolated 100ms desk tap followed by silence -> must be discarded (< minSpeechActiveChunks)
    segmenter.processChunk({ pcm16: sampleChunk, rms: 0.12 }, 600);
    for (let i = 7; i <= 11; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.006 }, i * 100);
    }
    expect(emitted).toHaveLength(0);

    // Real 400ms spoken phrase followed by 400ms pause -> emits valid RIFF WAV
    for (let i = 12; i <= 15; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.25 }, i * 100);
    }
    for (let i = 16; i <= 19; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.006 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
    expect(atob(emitted[0].wavBase64).slice(0, 4)).toBe('RIFF');
    expect(emitted[0].startOffsetMs).toBeLessThanOrEqual(1100);

    // Trailing phrase right before user hits Stop -> flushRemaining() emits immediately
    segmenter.processChunk({ pcm16: sampleChunk, rms: 0.21 }, 2200);
    segmenter.processChunk({ pcm16: sampleChunk, rms: 0.19 }, 2300);
    segmenter.flushRemaining();
    expect(emitted).toHaveLength(2);
    expect(segmenter.getSavedPercent()).toBeGreaterThan(30);
  });

  it('parseEcoUtteranceJson & transcribeAndTranslateWavEco extract verbatim + translation in a single Flash-Lite request', async () => {
    expect(parseEcoUtteranceJson('{"verbatim": "", "translation": "", "language": ""}')).toEqual({
      verbatimText: '',
      translatedText: '',
    });

    const fenced = parseEcoUtteranceJson(
      '```json\n{"verbatim": "Guten Morgen zusammen", "translation": "大家早安", "language": "de-DE"}\n```'
    );
    expect(fenced).toEqual({
      verbatimText: 'Guten Morgen zusammen',
      translatedText: '大家早安',
      detectedLanguage: 'de-DE',
    });

    let callCount = 0;
    const mockAi = {
      models: {
        generateContent: async () => {
          callCount++;
          return {
            text: JSON.stringify({
              verbatim: 'Quota saver cuts cost by eighty percent.',
              translation: '省額度模式可降低八成費用。',
              language: 'en-US',
            }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    const res = await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: encodePcmChunksToWavBase64([new Int16Array(160)], 16000),
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      customVocabulary: 'FlashNote',
      recentContext: ['Previous sentence'],
      clientFactory: () => mockAi,
    });

    expect(callCount).toBe(1);
    expect(res.verbatimText).toBe('Quota saver cuts cost by eighty percent.');
    expect(res.translatedText).toBe('省額度模式可降低八成費用。');
    expect(res.detectedLanguage).toBe('en-US');
  });

  it('parseEcoUtteranceJson never echoes German source text when translation is missing or JSON is truncated', () => {
    expect(
      parseEcoUtteranceJson('{"verbatim": "Das ist ein sehr langer deutscher Satz", "translation": ""}')
    ).toEqual({
      verbatimText: 'Das ist ein sehr langer deutscher Satz',
      translatedText: '',
    });

    const truncated = parseEcoUtteranceJson(
      '{"verbatim": "Wenn wir die Architektur auf lange Sicht skalieren wollen", "translation": "如果我們想要長期'
    );
    expect(truncated).toEqual({
      verbatimText: 'Wenn wir die Architektur auf lange Sicht skalieren wollen',
      translatedText: '',
    });

    expect(parseEcoUtteranceJson('{"verbatim": "broken')).toEqual({
      verbatimText: '',
      translatedText: '',
    });
  });

  it('needsTranslationRepair catches German/English echo while allowing valid Chinese with Latin tech terms', () => {
    const germanSentence =
      'Wenn wir über die Skalierung der verteilten Systeme sprechen müssen wir die Latenz beachten';
    expect(
      needsTranslationRepair(germanSentence, germanSentence, '繁體中文', 'de-DE')
    ).toBe(true);
    expect(
      needsTranslationRepair(
        germanSentence,
        `對 ${germanSentence}`,
        '繁體中文',
        'de-DE'
      )
    ).toBe(true);
    expect(needsTranslationRepair(germanSentence, '', '繁體中文', 'de-DE')).toBe(true);
    expect(
      needsTranslationRepair(
        'Wir nutzen Kubernetes in der Produktion.',
        '我們在正式環境中使用 Kubernetes。',
        '繁體中文',
        'de-DE'
      )
    ).toBe(false);
    expect(needsTranslationRepair('OKR', 'OKR', '繁體中文', 'en-US')).toBe(false);
  });

  it('transcribeAndTranslateWavEco self-heals when a long German utterance echoes German, and sets translationFailed if repair fails', async () => {
    const germanLong =
      'Das ist ein sehr langer deutscher Satz ohne Pause, den wir zuverlässig ins Chinesische übersetzen müssen.';
    let attempt = 0;
    const healingClient = {
      models: {
        generateContent: async () => {
          attempt++;
          if (attempt === 1) {
            return {
              text: JSON.stringify({
                verbatim: germanLong,
                translation: germanLong,
                language: 'de-DE',
              }),
            };
          }
          return {
            text: '這是一個沒有停頓的長德語句子，我們必須可靠地將它翻譯成繁體中文。',
          };
        },
      },
    } as unknown as GoogleGenAI;

    const healed = await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: encodePcmChunksToWavBase64([new Int16Array(160)], 16000),
      inputLanguage: 'de-DE',
      targetLanguage: '繁體中文',
      clientFactory: () => healingClient,
    });
    expect(attempt).toBe(2);
    expect(healed.verbatimText).toBe(germanLong);
    expect(healed.translatedText).toBe(
      '這是一個沒有停頓的長德語句子，我們必須可靠地將它翻譯成繁體中文。'
    );
    expect(healed.translationFailed).toBeUndefined();

    // When all retries fail to produce Chinese, translationFailed must be true (never output German as translation)
    let failCalls = 0;
    const failingClient = {
      models: {
        generateContent: async () => {
          failCalls++;
          if (failCalls === 1) {
            return {
              text: JSON.stringify({
                verbatim: germanLong,
                translation: germanLong,
                language: 'de-DE',
              }),
            };
          }
          return { text: germanLong };
        },
      },
    } as unknown as GoogleGenAI;

    const failed = await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: encodePcmChunksToWavBase64([new Int16Array(160)], 16000),
      inputLanguage: 'de-DE',
      targetLanguage: '繁體中文',
      clientFactory: () => failingClient,
    });
    expect(failCalls).toBe(3); // 1 eco call + 1 translateUtteranceFast + 1 strict retry
    expect(failed.verbatimText).toBe(germanLong);
    expect(failed.translatedText).toBe('');
    expect(failed.translationFailed).toBe(true);
  });

  it('translateUtteranceFast retries once with strict prompt when first response echoes German', async () => {
    const germanClause = 'Obwohl die Präsentation sehr schnell gesprochen wurde und kaum Pausen hatte';
    let calls = 0;
    const retryMock = {
      models: {
        generateContent: async () => {
          calls++;
          return {
            text:
              calls === 1
                ? germanClause
                : '儘管簡報語速非常快而且幾乎沒有停頓',
          };
        },
      },
    } as unknown as GoogleGenAI;

    const translated = await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: germanClause,
      inputLanguage: 'de-DE',
      targetLanguage: '繁體中文',
      recentContext: [],
      clientFactory: () => retryMock,
    });
    expect(calls).toBe(2);
    expect(translated).toBe('儘管簡報語速非常快而且幾乎沒有停頓');
  });

  it('EcoVadSegmenter uses relaxed continuous speech defaults (soft=14s, hard=20s)', () => {
    const emitted: Array<{ wavBase64: string; startOffsetMs: number; durationMs: number }> = [];
    const sampleChunk = new Int16Array(1600);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push(u),
    });

    // 9.6s continuous non-stop speech must NOT prematurely cut under relaxed 14s/20s defaults
    for (let i = 1; i <= 96; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.22 }, i * 100);
    }
    expect(emitted).toHaveLength(0);

    // 20.1s continuous non-stop speech hits the relaxed 20.0s (200 chunks) hard ceiling
    for (let i = 97; i <= 201; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.22 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
    expect(emitted[0].durationMs).toBeLessThanOrEqual(20000);
    expect(emitted[0].durationMs).toBeGreaterThanOrEqual(15000);
  });

  it('GeminiLiveTranscriber configures END_SENSITIVITY_LOW (1200ms) and triggers cadence flush with zero-drop hold buffer', async () => {
    let capturedConfig: Record<string, unknown> | undefined;
    let capturedCb: LiveCallbacks | undefined;
    const sentInputs: Array<Record<string, unknown>> = [];

    const mockClient = {
      live: {
        connect: async (params: {
          config: Record<string, unknown>;
          callbacks: LiveCallbacks;
        }) => {
          capturedConfig = params.config;
          capturedCb = params.callbacks;
          const session = {
            setupComplete: { sessionId: 'cadence-sess' },
            sendRealtimeInput: (payload: Record<string, unknown>) => {
              sentInputs.push(payload);
            },
            close: () => {},
          } as unknown as Session;
          params.callbacks.onmessage({
            setupComplete: { sessionId: 'cadence-sess' },
          } as unknown as LiveServerMessage);
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      languageCodes: ['de-DE'],
      softPunctuationFlushMs: 50,
      softBreathFlushMs: 70,
      hardUtteranceFlushMs: 120,
      cadenceHoldMs: 60,
      cadenceCooldownMs: 30,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    await transcriber.connect();

    const realtimeCfg = capturedConfig?.['realtimeInputConfig'] as
      | {
          automaticActivityDetection?: {
            endOfSpeechSensitivity?: unknown;
            silenceDurationMs?: number;
          };
        }
      | undefined;
    expect(realtimeCfg?.automaticActivityDetection?.endOfSpeechSensitivity).toBe(
      EndSensitivity.END_SENSITIVITY_LOW
    );
    expect(realtimeCfg?.automaticActivityDetection?.silenceDurationMs).toBe(1200);

    // Simulate speech onset + interim sentence punctuation past softPunctuationFlushMs
    transcriber.sendPcmChunk('P1', 0.25);
    await new Promise((r) => setTimeout(r, 65));
    capturedCb?.onmessage({
      serverContent: {
        interimInputTranscription: {
          text: 'Wir starten jetzt mit der Auswertung.',
        },
      },
    } as unknown as LiveServerMessage);

    // Must have flushed audioStreamEnd: true immediately without losing next chunk during hold
    expect(sentInputs).toContainEqual({ audioStreamEnd: true });
    transcriber.sendPcmChunk('HELD-CHUNK', 0.25);
    expect(sentInputs.some((p) => (p.audio as { data?: string } | undefined)?.data === 'HELD-CHUNK')).toBe(
      false
    );

    // Hold window drains HELD-CHUNK cleanly
    await new Promise((r) => setTimeout(r, 85));
    expect(sentInputs.some((p) => (p.audio as { data?: string } | undefined)?.data === 'HELD-CHUNK')).toBe(
      true
    );

    transcriber.close();
  });

  it('EcoVadSegmenter preserves 300ms trailing pad and seeds pre-roll across pause cuts with zero gap', () => {
    const emitted: Array<{
      wavBase64: string;
      startOffsetMs: number;
      durationMs: number;
      hasOverlapWithPrevious?: boolean;
    }> = [];
    const makeTaggedChunk = (tag: number) => new Int16Array(1600).fill(tag);
    const decodeWavTags = (wavBase64: string): number[] => {
      const raw = atob(wavBase64);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      const view = new DataView(bytes.buffer);
      const tags: number[] = [];
      for (let offset = 44; offset + 3199 < bytes.length; offset += 3200) {
        tags.push(view.getInt16(offset, true));
      }
      return tags;
    };

    const segmenter = new EcoVadSegmenter({
      pauseCutChunks: 8,
      trailingPadChunks: 3,
      minSpeechActiveChunks: 2,
      onUtteranceWav: (u) => emitted.push(u),
    });

    // 6 silent pre-roll chunks (1..6), 4 spoken chunks (7..10), 8 pause chunks (11..18)
    for (let i = 1; i <= 6; i++) {
      segmenter.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    for (let i = 7; i <= 10; i++) {
      segmenter.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.16 }, i * 100);
    }
    for (let i = 11; i <= 18; i++) {
      segmenter.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
    expect(decodeWavTags(emitted[0].wavBase64)).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
    ]);
    expect(emitted[0].startOffsetMs).toBe(0);
    expect(emitted[0].durationMs).toBe(1300);

    // Immediate next sentence starting at chunk 19 must include seeded pre-roll (14..18)
    segmenter.processChunk({ pcm16: makeTaggedChunk(19), rms: 0.16 }, 1900);
    segmenter.processChunk({ pcm16: makeTaggedChunk(20), rms: 0.16 }, 2000);
    for (let i = 21; i <= 28; i++) {
      segmenter.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }

    expect(emitted).toHaveLength(2);
    expect(decodeWavTags(emitted[1].wavBase64)).toEqual([
      14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    ]);
    expect(emitted[1].startOffsetMs).toBe(1300);
  });

  it('EcoVadSegmenter stays in speaking state across soft breath cuts so soft continuation words are not dropped', () => {
    const makeTaggedChunk = (tag: number) => new Int16Array(1600).fill(tag);
    const decodeWavTags = (wavBase64: string): number[] => {
      const raw = atob(wavBase64);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      const view = new DataView(bytes.buffer);
      const tags: number[] = [];
      for (let offset = 44; offset + 3199 < bytes.length; offset += 3200) {
        tags.push(view.getInt16(offset, true));
      }
      return tags;
    };

    // Case A: Soft continuation (rms = 0.018 in [sustainThreshold, onsetThreshold)) right after breath cut
    const emittedA: Array<{ wavBase64: string; hasOverlapWithPrevious?: boolean }> = [];
    const segA = new EcoVadSegmenter({
      preRollChunks: 2,
      pauseCutChunks: 8,
      trailingPadChunks: 3,
      softMaxChunks: 10,
      hardMaxChunks: 20,
      minSpeechActiveChunks: 2,
      minOnsetRms: 0.024,
      onUtteranceWav: (u) => emittedA.push(u),
    });

    for (let i = 1; i <= 8; i++) {
      segA.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.2 }, i * 100);
    }
    for (let i = 9; i <= 11; i++) {
      segA.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    expect(emittedA).toHaveLength(1);
    expect(segA.getStats().isSpeaking).toBe(true);

    // Immediate soft speech below onsetThreshold (0.024) but above sustainThreshold (0.014)
    segA.processChunk({ pcm16: makeTaggedChunk(12), rms: 0.018 }, 1200);
    segA.processChunk({ pcm16: makeTaggedChunk(13), rms: 0.018 }, 1300);
    for (let i = 14; i <= 21; i++) {
      segA.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    expect(emittedA).toHaveLength(2);
    const secondTags = decodeWavTags(emittedA[1].wavBase64);
    expect(secondTags).toContain(12);
    expect(secondTags).toContain(13);

    // Case B: Silence continues after breath cut -> emits 0 extra segments and exits to idle
    const emittedB: Array<{ wavBase64: string }> = [];
    const segB = new EcoVadSegmenter({
      preRollChunks: 2,
      pauseCutChunks: 8,
      trailingPadChunks: 3,
      softMaxChunks: 10,
      hardMaxChunks: 20,
      minSpeechActiveChunks: 2,
      minOnsetRms: 0.024,
      onUtteranceWav: (u) => emittedB.push(u),
    });
    for (let i = 1; i <= 8; i++) {
      segB.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.2 }, i * 100);
    }
    for (let i = 9; i <= 16; i++) {
      segB.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    expect(emittedB).toHaveLength(1);
    expect(segB.getStats().isSpeaking).toBe(false);
  });

  it('EcoVadSegmenter hard ceiling splits at lowest-energy valley with overlap and retains short trailing speech', () => {
    const emitted: Array<{
      wavBase64: string;
      startOffsetMs: number;
      hasOverlapWithPrevious?: boolean;
    }> = [];
    const makeTaggedChunk = (tag: number) => new Int16Array(1600).fill(tag);
    const decodeWavTags = (wavBase64: string): number[] => {
      const raw = atob(wavBase64);
      const bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      const view = new DataView(bytes.buffer);
      const tags: number[] = [];
      for (let offset = 44; offset + 3199 < bytes.length; offset += 3200) {
        tags.push(view.getInt16(offset, true));
      }
      return tags;
    };

    const segmenter = new EcoVadSegmenter({
      preRollChunks: 2,
      pauseCutChunks: 10,
      softMaxChunks: 12,
      hardMaxChunks: 20,
      minSpeechActiveChunks: 2,
      minOnsetRms: 0.024,
      onUtteranceWav: (u) => emitted.push(u),
    });

    // 20 continuous active chunks with an energy dip (valley) at chunks 16 & 17 (0-based indices 15 & 16)
    for (let i = 1; i <= 20; i++) {
      const rms = i === 16 || i === 17 ? 0.025 : 0.25;
      segmenter.processChunk({ pcm16: makeTaggedChunk(i), rms }, i * 100);
    }

    expect(emitted).toHaveLength(1);
    expect(emitted[0].hasOverlapWithPrevious).toBeUndefined();
    const firstTags = decodeWavTags(emitted[0].wavBase64);
    expect(firstTags[firstTags.length - 1]).toBe(18);

    // Only 1 additional spoken chunk after the hard cut must still emit on stop/pause because overlap active frames are recounted
    segmenter.processChunk({ pcm16: makeTaggedChunk(21), rms: 0.22 }, 2100);
    segmenter.flushRemaining();

    expect(emitted).toHaveLength(2);
    expect(emitted[1].hasOverlapWithPrevious).toBe(true);
    const secondTags = decodeWavTags(emitted[1].wavBase64);
    expect(secondTags.slice(0, 4)).toEqual([15, 16, 17, 18]);
    expect(secondTags).toContain(21);
  });

  it('EcoVadSegmenter flushRemaining flushes soft-spoken final pre-roll frames while ignoring pure silence', () => {
    const makeTaggedChunk = (tag: number) => new Int16Array(1600).fill(tag);

    const silentEmitted: Array<{ wavBase64: string }> = [];
    const silentSeg = new EcoVadSegmenter({
      onUtteranceWav: (u) => silentEmitted.push(u),
    });
    for (let i = 1; i <= 5; i++) {
      silentSeg.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    silentSeg.flushRemaining();
    expect(silentEmitted).toHaveLength(0);

    const softEmitted: Array<{ wavBase64: string; startOffsetMs: number }> = [];
    const softSeg = new EcoVadSegmenter({
      onUtteranceWav: (u) => softEmitted.push(u),
    });
    for (let i = 1; i <= 3; i++) {
      softSeg.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.008 }, i * 100);
    }
    for (let i = 4; i <= 6; i++) {
      softSeg.processChunk({ pcm16: makeTaggedChunk(i), rms: 0.012 }, i * 100);
    }
    expect(softSeg.getStats().isSpeaking).toBe(false);
    softSeg.flushRemaining();
    expect(softEmitted).toHaveLength(1);
    expect(softEmitted[0].startOffsetMs).toBe(0);
  });

  it('LiveVadStreamGate seeds tail pre-roll (with rms) across onSilencePause for immediate resumption while dropping steady silence', () => {
    const forwarded: Array<{ b64: string; rms: number }> = [];
    let pauseCount = 0;

    const gate = new LiveVadStreamGate({
      preRollChunks: 4,
      hangoverChunks: 5,
      minOnsetRms: 0.024,
      onForwardChunk: (b64, rms) => forwarded.push({ b64, rms }),
      onSilencePause: () => {
        pauseCount++;
      },
    });

    gate.processChunk({ base64Pcm: 'v-1', rms: 0.18 });
    for (let i = 1; i <= 5; i++) {
      gate.processChunk({ base64Pcm: `h-${i}`, rms: 0.006 });
    }
    expect(pauseCount).toBe(1);
    expect(forwarded).toEqual([
      { b64: 'v-1', rms: 0.18 },
      { b64: 'h-1', rms: 0.006 },
      { b64: 'h-2', rms: 0.006 },
      { b64: 'h-3', rms: 0.006 },
      { b64: 'h-4', rms: 0.006 },
      { b64: 'h-5', rms: 0.006 },
    ]);

    // Steady silence forwards 0 extra chunks
    for (let i = 1; i <= 3; i++) {
      gate.processChunk({ base64Pcm: `sil-${i}`, rms: 0.006 });
    }
    expect(forwarded).toHaveLength(6);

    // Trigger another pause and immediately resume on the very next chunk
    gate.processChunk({ base64Pcm: 'v-2', rms: 0.18 });
    for (let i = 1; i <= 5; i++) {
      gate.processChunk({ base64Pcm: `tail-${i}`, rms: 0.006 });
    }
    expect(pauseCount).toBe(2);
    const beforeImmediateResume = forwarded.length;

    gate.processChunk({ base64Pcm: 'v-3', rms: 0.19 });
    expect(forwarded.slice(beforeImmediateResume)).toEqual([
      { b64: 'tail-3', rms: 0.006 },
      { b64: 'tail-4', rms: 0.006 },
      { b64: 'tail-5', rms: 0.006 },
      { b64: 'v-3', rms: 0.19 },
    ]);
  });

  it('AdaptiveThresholdTracker keeps soft speech alive without inflating thresholds during quiet speech', () => {
    const emitted: Array<{ wavBase64: string }> = [];
    const chunk = new Int16Array(1600);
    const segmenter = new EcoVadSegmenter({
      pauseCutChunks: 5,
      onUtteranceWav: (u) => emitted.push(u),
    });

    // 20 frames of soft murmur in [sustainThreshold, onsetThreshold)
    for (let i = 1; i <= 20; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.02 }, i * 100);
    }

    // Soft onset followed by quiet sustain frames (0.016 >= sustainThreshold)
    for (let i = 21; i <= 23; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.026 }, i * 100);
    }
    for (let i = 24; i <= 25; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.016 }, i * 100);
    }
    expect(segmenter.getStats().isSpeaking).toBe(true);

    for (let i = 26; i <= 30; i++) {
      segmenter.processChunk({ pcm16: chunk, rms: 0.006 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
  });

  it('trimBoundaryOverlap handles English, German, CJK, single-char guards, duplicate stubs, and non-overlapping text', () => {
    expect(
      trimBoundaryOverlap(
        'we should finish the release',
        'The release is ready tomorrow.'
      )
    ).toBe('is ready tomorrow.');

    expect(
      trimBoundaryOverlap(
        'die Straße wird noch größer',
        'noch größer und schöner.'
      )
    ).toBe('und schöner.');

    expect(trimBoundaryOverlap('this is a', 'a brand new test')).toBe(
      'a brand new test'
    );
    expect(trimBoundaryOverlap('please check', 'Check the logs.')).toBe(
      'the logs.'
    );

    expect(
      trimBoundaryOverlap('我們今天要測試這個功能，', '這個功能非常重要。')
    ).toBe('非常重要。');

    expect(trimBoundaryOverlap('我買了', '了解這個需求')).toBe('了解這個需求');

    expect(trimBoundaryOverlap('Hello world', 'hello, world.')).toBe('');
    expect(trimBoundaryOverlap('大家早安', '早安')).toBe('');
    expect(trimBoundaryOverlap('First sentence.', 'Second sentence.')).toBe(
      'Second sentence.'
    );
  });

  it('transcribeAndTranslateWavEco injects overlap guidance only when overlapFromPrevious and recentContext are both present', async () => {
    const prompts: string[] = [];
    const mockAi = {
      models: {
        generateContent: async (req: {
          contents: Array<{ text?: string }>;
        }) => {
          prompts.push(req.contents[1]?.text ?? '');
          return {
            text: JSON.stringify({
              verbatim: 'new words',
              translation: '新詞彙',
              language: 'en-US',
            }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    const wav = encodePcmChunksToWavBase64([new Int16Array(160)], 16000);

    await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: wav,
      targetLanguage: '繁體中文',
      recentContext: ['prev line'],
      overlapFromPrevious: true,
      clientFactory: () => mockAi,
    });

    await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: wav,
      targetLanguage: '繁體中文',
      recentContext: [],
      overlapFromPrevious: true,
      clientFactory: () => mockAi,
    });

    await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: wav,
      targetLanguage: '繁體中文',
      recentContext: ['prev line'],
      overlapFromPrevious: false,
      clientFactory: () => mockAi,
    });

    expect(prompts).toHaveLength(3);
    expect(prompts[0]).toContain('0.4 秒與上一句尾端重疊');
    expect(prompts[0]).not.toContain('切勿重複輸出前文');
    expect(prompts[1]).not.toContain('0.4 秒與上一句尾端重疊');
    expect(prompts[2]).not.toContain('0.4 秒與上一句尾端重疊');
  });
});

describe('Per-Utterance Translation Resilience, Error Classification & Live Reconnect', () => {
  it('isTransientError distinguishes transient overload/network faults from permanent auth/client errors', () => {
    expect(isTransientError({ status: 429, message: 'Too Many Requests' })).toBe(true);
    expect(isTransientError({ status: 500, message: 'Internal error' })).toBe(true);
    expect(isTransientError({ status: 502, message: 'Bad Gateway' })).toBe(true);
    expect(isTransientError({ status: 503, message: 'Service Unavailable' })).toBe(true);
    expect(isTransientError({ status: 504, message: 'Gateway Timeout' })).toBe(true);
    expect(isTransientError({ error: { code: 503, status: 'UNAVAILABLE' } })).toBe(true);
    expect(isTransientError(new Error('RESOURCE_EXHAUSTED: quota exceeded temporarily'))).toBe(
      true
    );
    expect(isTransientError(new Error('TypeError: Failed to fetch'))).toBe(true);
    expect(isTransientError(new Error('Load failed'))).toBe(true);
    expect(isTransientError(new Error('gemini-3.5-flash-lite timed out after 12000ms'))).toBe(
      true
    );

    expect(isTransientError({ status: 400, message: 'Invalid argument' })).toBe(false);
    expect(isTransientError({ status: 401, message: 'Unauthorized' })).toBe(false);
    expect(isTransientError({ status: 403, message: 'Forbidden' })).toBe(false);
    expect(isTransientError(new Error('API_KEY_INVALID'))).toBe(false);
    expect(isTransientError({ error: { code: 403, status: 'PERMISSION_DENIED' } })).toBe(
      false
    );

    expect(formatTranslationErrorHint({ status: 429 })).toContain('429');
    expect(formatTranslationErrorHint({ status: 503 })).toContain('503');
    expect(formatTranslationErrorHint({ status: 403 })).toContain('API Key');
    expect(formatTranslationErrorHint(new Error('Failed to fetch'))).toContain('網路');
  });

  it('translateUtteranceFast retries transient 503/429/network errors and falls back to SUMMARY_AND_QA_MODEL (LOW), crediting actual succeeded model', async () => {
    const calls: Array<{ model: string; thinkingLevel?: unknown }> = [];
    const usageDeltas: Array<{ model: string; inputTokens: number; outputTokens: number }> =
      [];

    // Case 1: Recovers on Flash-Lite after 2 transient errors (503 + Failed to fetch)
    let case1Attempt = 0;
    const recoverClient = {
      models: {
        generateContent: async (req: {
          model: string;
          config?: { thinkingConfig?: { thinkingLevel?: unknown } };
        }) => {
          case1Attempt++;
          calls.push({
            model: req.model,
            thinkingLevel: req.config?.thinkingConfig?.thinkingLevel,
          });
          if (case1Attempt === 1) {
            throw Object.assign(new Error('503 UNAVAILABLE'), { status: 503 });
          }
          if (case1Attempt === 2) {
            throw new Error('Failed to fetch');
          }
          return {
            text: '這是重試後成功的翻譯。',
            usageMetadata: { promptTokenCount: 40, candidatesTokenCount: 12 },
          };
        },
      },
    } as unknown as GoogleGenAI;

    const recovered = await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: 'This translation succeeded after retries.',
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      recentContext: [],
      retryDelayMs: 0,
      clientFactory: () => recoverClient,
      onUsage: (d) =>
        usageDeltas.push({
          model: d.model,
          inputTokens: d.inputTokens,
          outputTokens: d.outputTokens,
        }),
    });

    expect(recovered).toBe('這是重試後成功的翻譯。');
    expect(calls).toHaveLength(3);
    expect(calls.every((c) => c.model === FAST_TEXT_MODEL)).toBe(true);
    expect(usageDeltas[0]?.model).toBe(FAST_TEXT_MODEL);

    // Case 2: Flash-Lite fails all 3 attempts -> falls back to SUMMARY_AND_QA_MODEL (ThinkingLevel.LOW)
    const fallbackCalls: Array<{ model: string; thinkingLevel?: unknown }> = [];
    const fallbackUsage: Array<{ model: string }> = [];
    const fallbackClient = {
      models: {
        generateContent: async (req: {
          model: string;
          config?: { thinkingConfig?: { thinkingLevel?: unknown } };
        }) => {
          fallbackCalls.push({
            model: req.model,
            thinkingLevel: req.config?.thinkingConfig?.thinkingLevel,
          });
          if (req.model === FAST_TEXT_MODEL) {
            throw Object.assign(new Error('429 RESOURCE_EXHAUSTED'), { status: 429 });
          }
          return {
            text: '由備援模型完成的繁體中文翻譯。',
            usageMetadata: { promptTokenCount: 60, candidatesTokenCount: 18 },
          };
        },
      },
    } as unknown as GoogleGenAI;

    const fallbackTranslated = await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: 'Fallback to helium when flash-lite is overloaded.',
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      recentContext: [],
      retryDelayMs: 0,
      clientFactory: () => fallbackClient,
      onUsage: (d) => fallbackUsage.push({ model: d.model }),
    });

    expect(fallbackTranslated).toBe('由備援模型完成的繁體中文翻譯。');
    expect(fallbackCalls.map((c) => c.model)).toEqual([
      FAST_TEXT_MODEL,
      FAST_TEXT_MODEL,
      FAST_TEXT_MODEL,
      SUMMARY_AND_QA_MODEL,
    ]);
    expect(fallbackCalls[3]?.thinkingLevel).toBe(ThinkingLevel.LOW);
    expect(fallbackUsage).toEqual([{ model: SUMMARY_AND_QA_MODEL }]);
  });

  it('translateUtteranceFast escalates strict echo repair to SUMMARY_AND_QA_MODEL, handles punctuation/numbers, and accepts short proper nouns', async () => {
    const escalatedCalls: Array<{ model: string; thinkingLevel?: unknown }> = [];
    const germanLong =
      'Obwohl wir die Architektur unter hoher Last ausführlich getestet haben';
    const escalateClient = {
      models: {
        generateContent: async (req: {
          model: string;
          config?: { thinkingConfig?: { thinkingLevel?: unknown } };
        }) => {
          escalatedCalls.push({
            model: req.model,
            thinkingLevel: req.config?.thinkingConfig?.thinkingLevel,
          });
          if (req.model === FAST_TEXT_MODEL) {
            return { text: germanLong };
          }
          return { text: '儘管我們已在高負載下詳細測試過該架構' };
        },
      },
    } as unknown as GoogleGenAI;

    const escalated = await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: germanLong,
      inputLanguage: 'de-DE',
      targetLanguage: '繁體中文',
      recentContext: [],
      retryDelayMs: 0,
      clientFactory: () => escalateClient,
    });
    expect(escalated).toBe('儘管我們已在高負載下詳細測試過該架構');
    expect(escalatedCalls).toEqual([
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
      { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
    ]);

    // Pure punctuation / numbers bypass API calls cleanly
    let apiCallsOnNonLexical = 0;
    const countingClient = {
      models: {
        generateContent: async () => {
          apiCallsOnNonLexical++;
          return { text: '' };
        },
      },
    } as unknown as GoogleGenAI;

    expect(
      await translateUtteranceFast({
        apiKey: 'test-key',
        verbatimText: '2026-12-17 ... 100%',
        targetLanguage: '繁體中文',
        recentContext: [],
        clientFactory: () => countingClient,
      })
    ).toBe('2026-12-17 ... 100%');
    expect(apiCallsOnNonLexical).toBe(0);

    // Untranslatable short proper-noun sequences do not fail even when model preserves original name
    const properNounClient = {
      models: {
        generateContent: async (req: { model: string }) => ({
          text: req.model === FAST_TEXT_MODEL ? 'Tobias Weber' : 'Tobias Weber',
        }),
      },
    } as unknown as GoogleGenAI;

    expect(
      await translateUtteranceFast({
        apiKey: 'test-key',
        verbatimText: 'Tobias Weber',
        inputLanguage: 'de-DE',
        targetLanguage: '繁體中文',
        recentContext: [],
        retryDelayMs: 0,
        clientFactory: () => properNounClient,
      })
    ).toBe('Tobias Weber');

    const brandClient = {
      models: {
        generateContent: async () => ({ text: 'OpenAI GPT-4o' }),
      },
    } as unknown as GoogleGenAI;

    expect(
      await translateUtteranceFast({
        apiKey: 'test-key',
        verbatimText: 'OpenAI GPT-4o',
        inputLanguage: 'en-US',
        targetLanguage: '繁體中文',
        recentContext: [],
        retryDelayMs: 0,
        clientFactory: () => brandClient,
      })
    ).toBe('OpenAI GPT-4o');
  });

  it('needsTranslationRepair accepts code-switched Chinese, multi-proper-noun translations, and acronyms while still catching echoes', () => {
    // Code-switched Chinese + English technical terms
    expect(
      needsTranslationRepair(
        '我們用 TypeScript 跟 Kubernetes 部署',
        '我們用 TypeScript 跟 Kubernetes 部署',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair(
        '這個 API endpoint 的 latency 太高了',
        '這個 API 端點的延遲太高了',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair(
        'Gemini Transcribe Live 很準',
        'Gemini Transcribe Live 很準',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);

    // Valid Chinese translations preserving multiple Latin proper nouns (>12 Latin chars)
    expect(
      needsTranslationRepair(
        'This is Gemini Transcribe Live 1.',
        '這是 Gemini Transcribe Live 1。',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair(
        'We use Kubernetes, Prometheus, and OpenTelemetry.',
        '我們使用 Kubernetes、Prometheus 和 OpenTelemetry。',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair(
        'ChatGPT and Claude',
        'ChatGPT 和 Claude',
        '繁體中文',
        'en-US'
      )
    ).toBe(false);
    expect(
      needsTranslationRepair(
        'Dr. Alexander Schmidt at Fraunhofer Institute.',
        'Fraunhofer Institute 的 Alexander Schmidt 博士。',
        '繁體中文',
        'de-DE'
      )
    ).toBe(false);

    // All-caps acronyms
    expect(needsTranslationRepair('API SDK', 'API SDK', '繁體中文', 'en-US')).toBe(
      false
    );

    // Still catches echoes & partial echoes & empty outputs
    const germanClause =
      'Wenn wir über die Architektur sprechen und das System skalieren';
    expect(
      needsTranslationRepair(germanClause, `對 ${germanClause}`, '繁體中文', 'de-DE')
    ).toBe(true);
    expect(
      needsTranslationRepair(
        germanClause,
        '當我們討論 Architektur sprechen und das System skalieren',
        '繁體中文',
        'de-DE'
      )
    ).toBe(true);
    expect(needsTranslationRepair(germanClause, '', '繁體中文', 'de-DE')).toBe(true);
  });

  it('transcribeAndTranslateWavEco retries transient 503 errors and falls back to gemini-transcribe-1 + translateUtteranceFast', async () => {
    const wav = encodePcmChunksToWavBase64([new Int16Array(160)], 16000);

    // Case 1: Transient 503 on first Eco attempt, recovers on second
    let ecoAttempts = 0;
    const retryEcoClient = {
      models: {
        generateContent: async () => {
          ecoAttempts++;
          if (ecoAttempts === 1) {
            throw Object.assign(new Error('503 UNAVAILABLE'), { status: 503 });
          }
          return {
            text: JSON.stringify({
              verbatim: 'Hello from eco retry.',
              translation: '來自省額度重試的問候。',
              language: 'en-US',
            }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    const ecoRes = await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: wav,
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      retryDelayMs: 0,
      clientFactory: () => retryEcoClient,
    });
    expect(ecoAttempts).toBe(2);
    expect(ecoRes.verbatimText).toBe('Hello from eco retry.');
    expect(ecoRes.translatedText).toBe('來自省額度重試的問候。');

    // Case 2: Flash-Lite fails all 3 Eco attempts with 503 -> falls back to gemini-transcribe-1 + helium translate
    const modelsCalled: string[] = [];
    const fallbackEcoClient = {
      models: {
        generateContent: async (req: { model: string }) => {
          modelsCalled.push(req.model);
          if (req.model === FAST_TEXT_MODEL) {
            throw Object.assign(new Error('503 overloaded'), { status: 503 });
          }
          if (req.model === BATCH_TRANSCRIBE_MODEL) {
            return { text: 'Spoken fallback sentence.' };
          }
          return { text: '已透過備援轉錄並完成翻譯。' };
        },
      },
    } as unknown as GoogleGenAI;

    const fallbackRes = await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: wav,
      inputLanguage: 'en-US',
      targetLanguage: '繁體中文',
      retryDelayMs: 0,
      clientFactory: () => fallbackEcoClient,
    });

    expect(fallbackRes.verbatimText).toBe('Spoken fallback sentence.');
    expect(fallbackRes.translatedText).toBe('已透過備援轉錄並完成翻譯。');
    expect(fallbackRes.translationFailed).toBeUndefined();
    expect(modelsCalled).toContain(BATCH_TRANSCRIBE_MODEL);
    expect(modelsCalled).toContain(SUMMARY_AND_QA_MODEL);
  });

  it('GeminiLiveTranscriber buffers PCM chunks on unexpected close and retries failed reconnect before succeeding', async () => {
    const capturedCallbacks: LiveCallbacks[] = [];
    const sentInputsBySocket: Array<Array<Record<string, unknown>>> = [];
    let connectAttempt = 0;

    const mockClient = {
      live: {
        connect: async (params: { callbacks: LiveCallbacks }) => {
          connectAttempt++;
          if (connectAttempt === 2) {
            throw new Error('Transient reconnect error');
          }
          const socketIdx = capturedCallbacks.length;
          capturedCallbacks.push(params.callbacks);
          const sent: Array<Record<string, unknown>> = [];
          sentInputsBySocket.push(sent);

          const session = {
            setupComplete: { sessionId: `reconn-sess-${socketIdx}` },
            sendRealtimeInput: (payload: Record<string, unknown>) => {
              sent.push(payload);
            },
            close: () => {},
          } as unknown as Session;

          queueMicrotask(() => {
            params.callbacks.onopen?.();
            params.callbacks.onmessage({
              setupComplete: { sessionId: `reconn-sess-${socketIdx}` },
            } as unknown as LiveServerMessage);
          });

          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const errors: Error[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: (err) => errors.push(err),
      },
    });

    await transcriber.connect();
    expect(capturedCallbacks).toHaveLength(1);

    // Unexpected socket drop on socket 0; reconnect attempt #1 (connectAttempt=2) fails, attempt #2 (connectAttempt=3) succeeds
    capturedCallbacks[0].onclose?.({ reason: '1006 abnormal' } as CloseEvent);

    // Chunk sent immediately while socket is reconnecting must be buffered, NOT sent to dead socket 0
    transcriber.sendPcmChunk('BUFFERED_DURING_DROP', 0.25);
    expect(
      sentInputsBySocket[0].some(
        (p) => (p.audio as { data?: string } | undefined)?.data === 'BUFFERED_DURING_DROP'
      )
    ).toBe(false);

    // Wait for 500ms retry delay + microtask setupComplete
    await new Promise((r) => setTimeout(r, 620));

    expect(errors).toHaveLength(0);
    expect(capturedCallbacks).toHaveLength(2);
    expect(
      sentInputsBySocket[1].some(
        (p) => (p.audio as { data?: string } | undefined)?.data === 'BUFFERED_DURING_DROP'
      )
    ).toBe(true);

    transcriber.close();
  });
});
