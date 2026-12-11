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
  FAST_TEXT_MODEL,
  needsTranslationRepair,
  ParallelTranslationQueue,
  parseEcoUtteranceJson,
  streamFollowUpAnswer,
  streamStructuredSummary,
  SUMMARY_AND_QA_MODEL,
  SUMMARY_PROMPT,
  transcribeAndTranslateWavEco,
  translateUtteranceFast,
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

describe('Split Model Routing (Flash-Lite Translation vs Gemini 4 Hydrogen Summary & Q&A)', () => {
  it('keeps per-utterance translation on gemini-3.5-flash-lite (MINIMAL) and upgrades summary + Q&A to gemini-4-hydrogen (LOW)', async () => {
    expect(FAST_TEXT_MODEL).toBe('gemini-3.5-flash-lite');
    expect(SUMMARY_AND_QA_MODEL).toBe('gemini-4-hydrogen');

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
            yield { text: '- Gemini 4 Hydrogen 摘要測試完成。' };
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
    expect(summary).toContain('Gemini 4 Hydrogen 摘要測試完成');
    expect(summaryChunks).toHaveLength(2);
    expect(streamCalls[0].model).toBe('gemini-4-hydrogen');
    expect(streamCalls[0].config).toEqual({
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
    expect(answer).toContain('Gemini 4 Hydrogen 摘要測試完成');
    expect(qaChunks).toHaveLength(2);
    expect(streamCalls[1].model).toBe('gemini-4-hydrogen');
    expect(streamCalls[1].config).toEqual({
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

  it('EcoVadSegmenter cuts continuous non-stop German speech under 10s (soft=6.5s, hard=9.5s defaults)', () => {
    const emitted: Array<{ wavBase64: string; startOffsetMs: number; durationMs: number }> = [];
    const sampleChunk = new Int16Array(1600);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push(u),
    });

    // 9.6s continuous non-stop speech -> must hit default 9.5s (95 chunks) hard ceiling
    for (let i = 1; i <= 96; i++) {
      segmenter.processChunk({ pcm16: sampleChunk, rms: 0.22 }, i * 100);
    }
    expect(emitted).toHaveLength(1);
    expect(emitted[0].durationMs).toBe(9500);
  });

  it('GeminiLiveTranscriber configures END_SENSITIVITY_HIGH (450ms) and triggers 5-8.5s cadence flush with zero-drop hold buffer', async () => {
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
      EndSensitivity.END_SENSITIVITY_HIGH
    );
    expect(realtimeCfg?.automaticActivityDetection?.silenceDurationMs).toBe(450);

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
});
