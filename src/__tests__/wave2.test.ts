import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { INPUT_LANG_OPTIONS, RecorderDock } from '../components/RecorderDock';
import { SettingsModal } from '../components/SettingsModal';
import {
  formatCustomVocabularyForPrompt,
  needsTranslationRepair,
  ParallelTranslationQueue,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  translateSegmentBatch,
  translateUtteranceFast,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { loadAppSettings, saveAppSettings } from '../services/storage';
import {
  getInputLanguageLabel,
  resolveBcp47LanguageCodes,
  type TranscriptSegment,
} from '../types/recording';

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

function createMockLiveClient(
  callbacksList: LiveCallbacks[],
  options?: { failCount?: number }
) {
  let calls = 0;
  return {
    live: {
      connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
        calls++;
        if (options?.failCount !== undefined && calls <= options.failCount) {
          throw new Error(`simulated drop failure #${calls}`);
        }
        callbacksList.push(callbacks);
        const session = {
          setupComplete: { sessionId: `w2-${callbacksList.length}` },
          sendRealtimeInput: () => {},
          close: () => {},
        } as unknown as Session;
        queueMicrotask(() => {
          callbacks.onmessage({
            setupComplete: { sessionId: `w2-${callbacksList.length}` },
          } as unknown as LiveServerMessage);
        });
        return session;
      },
    },
  } as unknown as GoogleGenAI;
}

describe('Wave 2: AbortSignal Propagation Across REST APIs', () => {
  it('aborts translateUtteranceFast during 429 retry backoff without retrying', async () => {
    const controller = new AbortController();
    let calls = 0;
    const mockClient = {
      models: {
        generateContent: async () => {
          calls++;
          setTimeout(() => controller.abort(), 15);
          const err = new Error('429 Too Many Requests') as Error & { status: number };
          err.status = 429;
          throw err;
        },
      },
    } as unknown as GoogleGenAI;

    const t0 = performance.now();
    await expect(
      translateUtteranceFast({
        apiKey: 'k',
        verbatimText: 'Hello team',
        targetLanguage: '繁體中文',
        recentContext: [],
        signal: controller.signal,
        clientFactory: () => mockClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toBe(1);
    expect(performance.now() - t0).toBeLessThan(300);
  });

  it('aborts translateSegmentBatch immediately without issuing per-item repairs or storing error strings', async () => {
    const controller = new AbortController();
    let calls = 0;
    const mockClient = {
      models: {
        generateContent: async () => {
          calls++;
          controller.abort();
          return {
            text: JSON.stringify({ translations: [] }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    await expect(
      translateSegmentBatch({
        apiKey: 'k',
        items: [
          { id: 'b1', verbatimText: 'First sentence here.' },
          { id: 'b2', verbatimText: 'Second sentence here.' },
        ],
        targetLanguage: '繁體中文',
        recentContext: [],
        signal: controller.signal,
        clientFactory: () => mockClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toBe(1);
  });

  it('aborts transcribeAndTranslateWavEco during transient failure without falling back to WAV transcribe', async () => {
    const controller = new AbortController();
    let calls = 0;
    const mockClient = {
      models: {
        generateContent: async () => {
          calls++;
          controller.abort();
          const err = new Error('503 Service Unavailable') as Error & { status: number };
          err.status = 503;
          throw err;
        },
      },
    } as unknown as GoogleGenAI;

    await expect(
      transcribeAndTranslateWavEco({
        apiKey: 'k',
        wavBase64: 'AAAA',
        targetLanguage: '繁體中文',
        signal: controller.signal,
        clientFactory: () => mockClient,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toBe(1);
  });
});

describe('Wave 2: Real RPM Counting & Stream 429 Retry-After', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('ParallelTranslationQueue.recordExternalRequest counts retries and external streams against RPM limits', async () => {
    vi.useFakeTimers();
    const starts: number[] = [];
    const queue = new ParallelTranslationQueue(1, {
      minIntervalMs: 0,
      maxRequestsPerMinute: 3,
    });

    queue.enqueue(async () => {
      starts.push(Date.now());
    });
    await vi.advanceTimersByTimeAsync(1);

    // Record 2 external requests (e.g. retry + summary stream) -> RPM window is now 3/3 full
    queue.recordExternalRequest();
    queue.recordExternalRequest();

    queue.enqueue(async () => {
      starts.push(Date.now());
    });

    await vi.advanceTimersByTimeAsync(10_000);
    expect(starts).toHaveLength(1); // throttled until rolling 60s window frees a slot

    await vi.advanceTimersByTimeAsync(50_100);
    expect(starts).toHaveLength(2);
  });

  it('streamStructuredSummary tracks onApiRequest and respects Retry-After on 429', async () => {
    vi.useFakeTimers();
    let calls = 0;
    let apiReqCount = 0;
    const mockClient = {
      models: {
        generateContentStream: async () => {
          calls++;
          if (calls === 1) {
            const err = new Error('429 rate limit') as Error & {
              status: number;
              headers: { get: (name: string) => string | null };
            };
            err.status = 429;
            err.headers = { get: (name) => (name === 'retry-after' ? '5' : null) };
            throw err;
          }
          async function* okGen() {
            yield { text: '### 💡 主要重點\n- 限流後成功' };
          }
          return okGen();
        },
      },
    } as unknown as GoogleGenAI;

    const promise = streamStructuredSummary({
      apiKey: 'k',
      segments: [makeSeg()],
      onApiRequest: () => {
        apiReqCount++;
      },
      onChunk: () => {},
      clientFactory: () => mockClient,
    });

    await vi.advanceTimersByTimeAsync(100);
    expect(calls).toBe(1);
    expect(apiReqCount).toBe(1);

    // Must wait >= 5000ms (Retry-After: 5) before retrying
    await vi.advanceTimersByTimeAsync(4_000);
    expect(calls).toBe(1);

    await vi.advanceTimersByTimeAsync(2_000);
    const result = await promise;
    expect(calls).toBe(2);
    expect(apiReqCount).toBe(2);
    expect(result).toContain('限流後成功');
  });
});

describe('Wave 2: systemInstruction Extraction & Vocabulary Deduplication', () => {
  it('formatCustomVocabularyForPrompt deduplicates case-insensitively and caps at 250 terms', () => {
    const rawTerms = ['FlashNote', 'flashnote', '  Kubernetes ', ''];
    for (let i = 0; i < 300; i++) {
      rawTerms.push(`Term${i}`);
    }
    const formatted = formatCustomVocabularyForPrompt(rawTerms.join(', '));
    const list = formatted.split(', ');
    expect(list[0]).toBe('FlashNote');
    expect(list[1]).toBe('Kubernetes');
    expect(list).toHaveLength(250);
  });

  it('places static rules and deduplicated vocab in config.systemInstruction rather than contents', async () => {
    const reqs: Array<{
      contents: unknown;
      config?: { systemInstruction?: string };
    }> = [];
    const mockClient = {
      models: {
        generateContent: async (req: {
          contents: unknown;
          config?: { systemInstruction?: string };
        }) => {
          reqs.push(req);
          if (reqs.length === 1) {
            return { text: '我們用 Kubernetes 部署。' };
          }
          if (reqs.length === 2) {
            return {
              text: JSON.stringify({
                translations: [
                  { id: '1', translation: '第一句。' },
                  { id: '2', translation: '第二句。' },
                ],
              }),
            };
          }
          return {
            text: JSON.stringify({
              verbatim: 'Hello Kubernetes.',
              translation: '你好 Kubernetes。',
              language: 'en-US',
            }),
          };
        },
      },
    } as unknown as GoogleGenAI;

    await translateUtteranceFast({
      apiKey: 'k',
      verbatimText: 'We deploy with Kubernetes.',
      targetLanguage: '繁體中文',
      customVocabulary: 'Kubernetes, kubernetes, FlashNote',
      recentContext: [],
      clientFactory: () => mockClient,
    });
    expect(reqs[0].config?.systemInstruction).toContain('Kubernetes, FlashNote');
    expect(String(reqs[0].contents)).not.toContain('專有名詞詞庫參考');
    expect(String(reqs[0].contents)).toContain('We deploy with Kubernetes.');

    await translateSegmentBatch({
      apiKey: 'k',
      items: [
        { id: '1', verbatimText: 'First.' },
        { id: '2', verbatimText: 'Second.' },
      ],
      targetLanguage: '繁體中文',
      customVocabulary: 'FlashNote, flashnote',
      recentContext: [],
      clientFactory: () => mockClient,
    });
    expect(reqs[1].config?.systemInstruction).toContain('FlashNote');
    expect(String(reqs[1].contents)).not.toContain('專有名詞詞庫參考');

    await transcribeAndTranslateWavEco({
      apiKey: 'k',
      wavBase64: 'AAAA',
      targetLanguage: '繁體中文',
      customVocabulary: 'Gemini, gemini',
      clientFactory: () => mockClient,
    });
    expect(reqs[2].config?.systemInstruction).toContain('Gemini');
    const ecoTextPart = (reqs[2].contents as Array<{ text?: string }>).find(
      (p) => p.text
    )?.text;
    expect(ecoTextPart).not.toContain('專有名詞詞庫提示');
  });
});

describe('Wave 2: Live Soft Natural-Boundary Rotation & Online-Aware Reconnect', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('defers rotation during active speech in soft window until inputTranscription, and rotates immediately when silent', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      rotateIntervalMs: 10_000,
      rotateSoftWindowMs: 3_000,
      clientFactory: () => createMockLiveClient(callbacksList),
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    // Start speaking before soft window (7_000ms)
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Speaking continuously right now' },
      },
    } as unknown as LiveServerMessage);

    await vi.advanceTimersByTimeAsync(7_200);
    expect(callbacksList).toHaveLength(1); // deferred during active speech!

    // Natural sentence end triggers immediate soft rotation
    callbacksList[0].onmessage({
      serverContent: {
        inputTranscription: { text: 'Speaking continuously right now.' },
      },
    } as unknown as LiveServerMessage);
    await vi.advanceTimersByTimeAsync(50);
    expect(callbacksList).toHaveLength(2);

    // Socket 2 is silent at soft window (7_000ms later) -> rotates right away
    await vi.advanceTimersByTimeAsync(7_100);
    expect(callbacksList).toHaveLength(3);

    transcriber.close();
  });

  it('rotates on notifySilencePause() inside soft window and hard-caps at rotateIntervalMs', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      rotateIntervalMs: 10_000,
      rotateSoftWindowMs: 3_000,
      clientFactory: () => createMockLiveClient(callbacksList),
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    // Active speech into soft window -> silence pause rotates cleanly
    callbacksList[0].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Pause boundary phrase' },
      },
    } as unknown as LiveServerMessage);
    await vi.advanceTimersByTimeAsync(7_200);
    expect(callbacksList).toHaveLength(1);

    transcriber.notifySilencePause();
    await vi.advanceTimersByTimeAsync(50);
    expect(callbacksList).toHaveLength(2);

    // Continuous speech with no pauses -> hard cap at 10_000ms forces rotation
    callbacksList[1].onmessage({
      serverContent: {
        interimInputTranscription: { text: 'Non-stop monologue' },
      },
    } as unknown as LiveServerMessage);
    await vi.advanceTimersByTimeAsync(9_000);
    expect(callbacksList).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(1_100);
    expect(callbacksList).toHaveLength(3);

    transcriber.close();
  });

  it('retries up to 5 attempts by default, accelerates backoff on window online event, and calls onReconnected', async () => {
    vi.useFakeTimers();
    const callbacksList: LiveCallbacks[] = [];
    let reconnectedCount = 0;
    // Fail initial reconnect attempt (call #2) so waitReconnectDelay(5000ms) is entered; succeed on call #3
    const connectSpy = vi.fn(
      async ({ callbacks }: { callbacks: LiveCallbacks }) => {
        const callNum = connectSpy.mock.calls.length;
        if (callNum === 2) {
          throw new Error('offline');
        }
        callbacksList.push(callbacks);
        const session = {
          setupComplete: { sessionId: `rec-${callNum}` },
          sendRealtimeInput: () => {},
          close: () => {},
        } as unknown as Session;
        queueMicrotask(() => {
          callbacks.onmessage({
            setupComplete: { sessionId: `rec-${callNum}` },
          } as unknown as LiveServerMessage);
        });
        return session;
      }
    );
    const mockClient = {
      live: {
        connect: connectSpy,
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      reconnectBaseDelayMs: 5_000,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onReconnected: () => {
          reconnectedCount++;
        },
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    // Trigger unexpected drop -> attempt 1 fails -> waits up to 5000ms
    callbacksList[0].onclose?.({ code: 1006, reason: 'wifi switched' } as CloseEvent);
    await vi.advanceTimersByTimeAsync(20);
    expect(connectSpy).toHaveBeenCalledTimes(2);

    // Firing browser 'online' event wakes retry immediately without waiting 5000ms!
    window.dispatchEvent(new Event('online'));
    await vi.advanceTimersByTimeAsync(20);
    expect(connectSpy).toHaveBeenCalledTimes(3);
    expect(reconnectedCount).toBe(1);

    transcriber.close();
  });

  it('attempts 5 total reconnects by default before surfacing exhaustion error', async () => {
    let totalConnects = 0;
    const callbacksList: LiveCallbacks[] = [];
    const errors: Error[] = [];

    const mockClient = {
      live: {
        connect: async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          totalConnects++;
          if (totalConnects > 1) {
            throw new Error('503 down');
          }
          callbacksList.push(callbacks);
          const session = {
            setupComplete: { sessionId: 'init' },
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: 'init' },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'k',
      reconnectBaseDelayMs: 0,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: (e) => errors.push(e),
      },
    });

    await transcriber.connect();
    callbacksList[0].onclose?.({ code: 1006, reason: 'lost' } as CloseEvent);
    await vi.waitFor(() => {
      expect(errors).toHaveLength(1);
    });
    // 1 initial connect + 5 default reconnect attempts = 6
    expect(totalConnects).toBe(6);
    transcriber.close();
  });
});

describe('Wave 2: Multilingual Input Modes & Enhanced Echo Repair', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('resolves BCP-47 codes, labels, and persists zh-TW, zh-en, and ja-JP', () => {
    expect(resolveBcp47LanguageCodes('zh-TW')).toEqual(['cmn-Hant-TW']);
    expect(resolveBcp47LanguageCodes('zh-en')).toEqual(['cmn-Hant-TW', 'en-US']);
    expect(resolveBcp47LanguageCodes('ja-JP')).toEqual(['ja-JP']);

    expect(getInputLanguageLabel('zh-TW')).toBe('中文 (ZH)');
    expect(getInputLanguageLabel('zh-en')).toBe('中＋英');
    expect(getInputLanguageLabel('ja-JP')).toBe('日文 (JA)');

    for (const mode of ['zh-TW', 'zh-en', 'ja-JP'] as const) {
      saveAppSettings({
        apiKey: 'AIzaTestKey',
        inputLanguage: mode,
        targetLanguage: '繁體中文',
        customVocabulary: '',
        transcriptionMode: 'live',
        vadEnabled: true,
      });
      expect(loadAppSettings().inputLanguage).toBe(mode);
    }
  });

  it('detects newly covered echo cases in needsTranslationRepair', () => {
    // en-de German sentence without umlauts echoed into English
    expect(
      needsTranslationRepair(
        'Das ist nicht ein Problem',
        'Das ist nicht ein Problem',
        'English',
        'en-de'
      )
    ).toBe(true);

    // Short Japanese phrase containing kanji + 2 kana echoed into 繁體中文
    expect(
      needsTranslationRepair('確認した', '確認した', '繁體中文', 'ja-JP')
    ).toBe(true);

    // Chinese source echoed untranslated into 日本語
    expect(
      needsTranslationRepair(
        '我們明天討論專案進度',
        '我們明天討論專案進度',
        '日本語',
        'zh-TW'
      )
    ).toBe(true);

    // Chinese source echoed untranslated into 한국어
    expect(
      needsTranslationRepair(
        '今天會議結束',
        '今天會議結束',
        '한국어',
        'zh-TW'
      )
    ).toBe(true);
  });

  it('restricts RecorderDock quick options to en-US, de-DE, fr-FR, and auto while SettingsModal keeps all 8', () => {
    expect(INPUT_LANG_OPTIONS.map((o) => o.id)).toEqual([
      'en-US',
      'de-DE',
      'fr-FR',
      'auto',
    ]);

    const noop = () => {};
    const dockEnHtml = renderToStaticMarkup(
      React.createElement(RecorderDock, {
        phase: 'IDLE',
        elapsedMs: 0,
        audioRms: 0,
        isWakeLockActive: false,
        hasContent: false,
        inputLanguage: 'en-US',
        transcriptionMode: 'live',
        vadEnabled: true,
        isVadSpeaking: false,
        vadSavedPercent: 0,
        onChangeInputLanguage: noop,
        onChangeTranscriptionMode: noop,
        onToggleVadEnabled: noop,
        onStartRecording: noop,
        onCancelConnecting: noop,
        onStopRecording: noop,
        onNewSession: noop,
        onShareReport: noop,
        onDownloadMarkdown: noop,
      })
    );

    expect(dockEnHtml).toContain('btn-input-lang-en-US');
    expect(dockEnHtml).toContain('btn-input-lang-de-DE');
    expect(dockEnHtml).toContain('btn-input-lang-fr-FR');
    expect(dockEnHtml).toContain('btn-input-lang-auto');
    expect(dockEnHtml).not.toContain('btn-input-lang-zh-TW');
    expect(dockEnHtml).not.toContain('btn-input-lang-zh-en');
    expect(dockEnHtml).not.toContain('btn-input-lang-ja-JP');
    expect(dockEnHtml).not.toContain('btn-input-lang-en-de');
    expect(dockEnHtml).not.toContain('class="wake-badge"');

    const dockZhHtml = renderToStaticMarkup(
      React.createElement(RecorderDock, {
        phase: 'IDLE',
        elapsedMs: 0,
        audioRms: 0,
        isWakeLockActive: false,
        hasContent: false,
        inputLanguage: 'zh-TW',
        transcriptionMode: 'live',
        vadEnabled: true,
        isVadSpeaking: false,
        vadSavedPercent: 0,
        onChangeInputLanguage: noop,
        onChangeTranscriptionMode: noop,
        onToggleVadEnabled: noop,
        onStartRecording: noop,
        onCancelConnecting: noop,
        onStopRecording: noop,
        onNewSession: noop,
        onShareReport: noop,
        onDownloadMarkdown: noop,
      })
    );

    expect(dockZhHtml).toContain('btn-input-lang-en-US');
    expect(dockZhHtml).toContain('btn-input-lang-de-DE');
    expect(dockZhHtml).toContain('btn-input-lang-fr-FR');
    expect(dockZhHtml).toContain('btn-input-lang-auto');
    expect(dockZhHtml).not.toContain('btn-input-lang-zh-TW');
    expect(dockZhHtml).not.toContain('input-lang-btn is-active');
    expect(dockZhHtml).toContain('class="wake-badge"');
    expect(dockZhHtml).toContain('中文 (ZH)');

    const settingsHtml = renderToStaticMarkup(
      React.createElement(SettingsModal, {
        isOpen: true,
        settings: {
          apiKey: '',
          inputLanguage: 'en-US',
          targetLanguage: '繁體中文',
          customVocabulary: '',
          transcriptionMode: 'live',
          vadEnabled: true,
        },
        onSave: noop,
        onClose: noop,
      })
    );

    for (const mode of [
      'en-US',
      'zh-TW',
      'zh-en',
      'ja-JP',
      'de-DE',
      'fr-FR',
      'en-de',
      'auto',
    ] as const) {
      expect(settingsHtml).toContain(`<option value="${mode}"`);
    }
  });
});
