import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  GoogleGenAI,
  LiveCallbacks,
  LiveServerMessage,
  Session,
} from '@google/genai';
import { MarkdownBlock } from '../components/MarkdownBlock';
import {
  MobileAudioCapture,
  createLazyPcmChunk,
  type AudioInterruptionEvent,
} from '../services/audioCapture';
import {
  SUMMARY_PROMPT,
  buildSummaryPrompt,
  needsTranslationRepair,
  parseEcoUtteranceJson,
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  transcribeWavFallbackFast,
  translateUtteranceFast,
} from '../services/geminiTextService';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import {
  getTrackedModelLabel,
  usageMonitor,
} from '../services/usageMonitor';
import { LiveVadStreamGate } from '../services/vadEngine';
import type {
  RecordingSessionRecord,
  TargetLanguage,
  TranscriptSegment,
} from '../types/recording';
import { downloadMarkdownFile, shareOrCopyReport } from '../utils/exportShare';
import { BoxcarDownsampler16k } from '../utils/pcmUtils';

describe('Sections 2 & 3 Comprehensive Improvements', () => {
  beforeEach(() => {
    localStorage.clear();
    usageMonitor.reloadFromStorage();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('1. BoxcarDownsampler16k downsamples 48kHz/44.1kHz, anti-aliases high frequencies, preserves phase across chunks, and resets', () => {
    const down48 = new BoxcarDownsampler16k(16000);
    const step = new Float32Array(480).fill(0.5);
    const out48 = down48.process(step, 48000);
    expect(out48.length).toBe(160);
    expect(Math.abs(out48[0] - Math.round(0.5 * 0x7fff))).toBeLessThanOrEqual(2);

    const down44 = new BoxcarDownsampler16k(16000);
    const buf44 = new Float32Array(4410).fill(0.25);
    const out44 = down44.process(buf44, 44100);
    expect(Math.abs(out44.length - 1600)).toBeLessThanOrEqual(1);
    expect(Math.abs(out44[0] - Math.round(0.25 * 0x7fff))).toBeLessThanOrEqual(2);

    // 16kHz sampled at 48kHz repeats [+0.8, -0.8, 0]: boxcar averages each 3-sample cell to 0,
    // unlike raw 3:1 decimation which would alias to a constant +0.8 DC offset.
    const hfSignal = new Float32Array(480);
    const pattern = [0.8, -0.8, 0];
    for (let i = 0; i < hfSignal.length; i++) {
      hfSignal[i] = pattern[i % 3];
    }
    const antiAlias = new BoxcarDownsampler16k(16000);
    const outHf = antiAlias.process(hfSignal, 48000);
    expect(outHf.length).toBe(160);
    const maxAbsHf = outHf.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    expect(maxAbsHf).toBeLessThan(10);

    // Continuous phase carry across 128-sample WebAudio quanta matches single-shot output
    const contiguous = new Float32Array(1280);
    for (let i = 0; i < contiguous.length; i++) {
      contiguous[i] = Math.sin((2 * Math.PI * 440 * i) / 48000) * 0.6;
    }
    const singleShot = new BoxcarDownsampler16k(16000).process(contiguous, 48000);
    const chunked = new BoxcarDownsampler16k(16000);
    const streamedSamples: number[] = [];
    for (let offset = 0; offset < contiguous.length; offset += 128) {
      const piece = chunked.process(contiguous.subarray(offset, offset + 128), 48000);
      for (const sample of piece) {
        streamedSamples.push(sample);
      }
    }
    expect(streamedSamples).toEqual(Array.from(singleShot));

    // reset() clears accumulated phase and sum
    const partial = new BoxcarDownsampler16k(16000);
    partial.process(new Float32Array([0.9, 0.9]), 48000);
    partial.reset();
    const afterReset = partial.process(new Float32Array([0, 0, 0]), 48000);
    expect(afterReset[0]).toBe(0);
  });

  it('2. Lazy PcmChunkEvent skips base64 encoding for silent VAD-dropped chunks and caches encoded spoken/pre-roll chunks', () => {
    const btoaSpy = vi.spyOn(globalThis, 'btoa');
    const pcmSilent = new Int16Array(1600);
    const pcmSpeech = new Int16Array(1600).fill(500);

    const forwarded: string[] = [];
    const gate = new LiveVadStreamGate({
      preRollChunks: 2,
      hangoverChunks: 2,
      minOnsetRms: 0.05,
      onForwardChunk: (b64) => forwarded.push(b64),
      onSilencePause: () => {},
    });

    // Feed 10 silent chunks: pre-roll evicts older silent chunks without ever encoding base64Pcm
    for (let i = 0; i < 10; i++) {
      gate.processChunk(createLazyPcmChunk(pcmSilent, 0.005));
    }
    expect(forwarded).toHaveLength(0);
    expect(btoaSpy).not.toHaveBeenCalled();

    // Feed 1 spoken chunk: triggers pre-roll (last 2 silent chunks) + current spoken chunk = 3 base64 encodings
    const spokenChunk = createLazyPcmChunk(pcmSpeech, 0.25);
    gate.processChunk(spokenChunk);
    expect(forwarded).toHaveLength(3);
    expect(btoaSpy).toHaveBeenCalledTimes(3);

    // Repeated read on cached lazy chunk must not call btoa again
    const again = spokenChunk.base64Pcm;
    expect(again).toBe(forwarded[2]);
    expect(btoaSpy).toHaveBeenCalledTimes(3);
  });

  it('3. MobileAudioCapture falls back from 16kHz AudioContext constraint and handles interrupted/resumed/track-ended events', async () => {
    const audioCtxListeners = new Map<string, Set<() => void>>();
    const trackListeners = new Map<string, Set<() => void>>();
    const ctorArgs: Array<AudioContextOptions | undefined> = [];

    let currentState = 'running';
    const resumeMock = vi.fn(async () => {
      currentState = 'running';
    });

    class FallbackAudioContext {
      constructor(options?: AudioContextOptions) {
        ctorArgs.push(options);
        if (options?.sampleRate === 16000) {
          throw new RangeError('16kHz not supported');
        }
      }
      get state(): AudioContextState {
        return currentState as AudioContextState;
      }
      destination = {} as AudioDestinationNode;
      sampleRate = 48000;
      resume = resumeMock;
      close = vi.fn(async () => {
        currentState = 'closed';
      });
      addEventListener = vi.fn((ev: string, cb: () => void) => {
        if (!audioCtxListeners.has(ev)) audioCtxListeners.set(ev, new Set());
        audioCtxListeners.get(ev)?.add(cb);
      });
      removeEventListener = vi.fn((ev: string, cb: () => void) => {
        audioCtxListeners.get(ev)?.delete(cb);
      });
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

    const mockTrack = {
      stop: vi.fn(),
      addEventListener: vi.fn((ev: string, cb: () => void) => {
        if (!trackListeners.has(ev)) trackListeners.set(ev, new Set());
        trackListeners.get(ev)?.add(cb);
      }),
      removeEventListener: vi.fn((ev: string, cb: () => void) => {
        trackListeners.get(ev)?.delete(cb);
      }),
    };

    vi.stubGlobal('AudioContext', FallbackAudioContext);
    vi.stubGlobal('navigator', {
      mediaDevices: {
        getUserMedia: vi.fn(async () => ({
          getTracks: () => [mockTrack],
        })),
      },
    });

    const interruptions: AudioInterruptionEvent[] = [];
    const capture = new MobileAudioCapture();
    await capture.start(
      () => {},
      () => {},
      { onInterruption: (evt) => interruptions.push(evt) }
    );

    // Tried 16000Hz first, then fell back cleanly
    expect(ctorArgs[0]).toEqual({ sampleRate: 16000 });
    expect(ctorArgs.length).toBe(2);

    // System interrupts AudioContext (e.g. phone call / backgrounded iOS tab)
    currentState = 'interrupted';
    for (const cb of audioCtxListeners.get('statechange') ?? []) {
      cb();
    }
    expect(interruptions.at(-1)?.kind).toBe('interrupted');

    // User returns to foreground -> visibilitychange calls resume() and emits 'resumed'
    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      value: 'visible',
    });
    document.dispatchEvent(new Event('visibilitychange'));
    await vi.waitFor(() => {
      expect(interruptions.some((e) => e.kind === 'resumed')).toBe(true);
    });
    expect(resumeMock).toHaveBeenCalled();

    // Physical track ends (Bluetooth disconnect / revoked permission) -> 'track-ended'
    for (const cb of trackListeners.get('ended') ?? []) {
      cb();
    }
    expect(interruptions.at(-1)?.kind).toBe('track-ended');

    await capture.stop();
    expect(audioCtxListeners.get('statechange')?.size ?? 0).toBe(0);
    expect(trackListeners.get('ended')?.size ?? 0).toBe(0);
  });

  it('4. GeminiLiveTranscriber recovers via multi-attempt hotSwapSession, surfaces exhaustion, and reports post-rotation onerror', async () => {
    const callbacksList: LiveCallbacks[] = [];
    const sessions: Array<{
      sendRealtimeInput: ReturnType<typeof vi.fn>;
      close: ReturnType<typeof vi.fn>;
    }> = [];
    let connectCallCount = 0;

    const createMockClient = () =>
      ({
        live: {
          connect: vi.fn(async ({ callbacks }: { callbacks: LiveCallbacks }) => {
            connectCallCount++;
            if (connectCallCount === 2) {
              throw new Error('temporary 503 during reconnect');
            }
            const sess = {
              sendRealtimeInput: vi.fn(),
              close: vi.fn(),
            };
            callbacksList.push(callbacks);
            sessions.push(sess);
            queueMicrotask(() => {
              callbacks.onopen?.();
              callbacks.onmessage?.({
                setupComplete: { sessionId: `sess-${sessions.length}` },
              } as unknown as LiveServerMessage);
            });
            return sess as unknown as Session;
          }),
        },
      }) as unknown as GoogleGenAI;

    const notices: string[] = [];
    const errors: Error[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      maxReconnectAttempts: 3,
      reconnectBaseDelayMs: 1,
      clientFactory: createMockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onStatusNotice: (n) => notices.push(n),
        onError: (e) => errors.push(e),
      },
    });

    await transcriber.connect();
    expect(sessions).toHaveLength(1);

    // Trigger unexpected mid-recording drop on session 1: attempt 1 fails, attempt 2 succeeds
    callbacksList[0].onclose?.({ reason: '1011 internal' } as CloseEvent);
    // Buffer PCM chunk while hot-swap is in flight
    transcriber.sendPcmChunk('BUFFERED_PCM_CHUNK', 0.3);

    await vi.waitFor(() => {
      expect(sessions).toHaveLength(2);
      expect(sessions[1].sendRealtimeInput).toHaveBeenCalled();
    });

    const sentBuffered = sessions[1].sendRealtimeInput.mock.calls.some(
      (call) =>
        (call[0] as { audio?: { data?: string } })?.audio?.data ===
        'BUFFERED_PCM_CHUNK'
    );
    expect(sentBuffered).toBe(true);
    expect(notices.some((n) => n.includes('重試'))).toBe(true);
    expect(notices.at(-1)).toBe('');

    // Verify post-rotation onerror on the newly rotated active session fires callbacks.onError
    callbacksList[1].onerror?.({
      message: 'rotated socket fatal error',
    } as ErrorEvent);
    expect(errors.map((e) => e.message)).toContain('rotated socket fatal error');
    transcriber.close();

    // Exhausted retries case: session 1 drops and all reconnect attempts fail -> reports error + notice
    let failCount = 0;
    const exhaustedClient = {
      live: {
        connect: vi.fn(async ({ callbacks }: { callbacks: LiveCallbacks }) => {
          failCount++;
          if (failCount > 1) {
            throw new Error('503 persistent outage');
          }
          const sess = { sendRealtimeInput: vi.fn(), close: vi.fn() };
          queueMicrotask(() => {
            callbacks.onopen?.();
            callbacks.onmessage?.({
              setupComplete: { sessionId: 'sess-exhaust' },
            } as unknown as LiveServerMessage);
          });
          (callbacksList as LiveCallbacks[])[99] = callbacks;
          return sess as unknown as Session;
        }),
      },
    } as unknown as GoogleGenAI;

    const exhaustNotices: string[] = [];
    const exhaustErrors: Error[] = [];
    const exhaustTranscriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      maxReconnectAttempts: 2,
      reconnectBaseDelayMs: 1,
      clientFactory: () => exhaustedClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onStatusNotice: (n) => exhaustNotices.push(n),
        onError: (e) => exhaustErrors.push(e),
      },
    });

    await exhaustTranscriber.connect();
    callbacksList[99].onclose?.({ reason: '1006 lost' } as CloseEvent);
    await vi.waitFor(() => {
      expect(exhaustErrors.length).toBe(1);
    });
    expect(exhaustNotices.at(-1)).toContain('串流連線已中斷');
    exhaustTranscriber.close();
  });

  it('5. Transient 429/503 retries succeed across WAV fallback, Eco, translation, and mid-stream summary recovery', async () => {
    const err503 = Object.assign(new Error('503 Service Unavailable'), { status: 503 });
    const err429 = Object.assign(new Error('429 Too Many Requests'), { status: 429 });

    // WAV fallback retry
    let wavCalls = 0;
    const wavClient = {
      models: {
        generateContent: vi.fn(async () => {
          wavCalls++;
          if (wavCalls === 1) throw err503;
          return { text: 'Recovered WAV verbatim' };
        }),
      },
    } as unknown as GoogleGenAI;
    const wavText = await transcribeWavFallbackFast({
      apiKey: 'k',
      wavBase64: 'AAA=',
      retryBaseDelayMs: 1,
      clientFactory: () => wavClient,
    });
    expect(wavCalls).toBe(2);
    expect(wavText).toBe('Recovered WAV verbatim');

    // Eco WAV retry on 429
    let ecoCalls = 0;
    const ecoClient = {
      models: {
        generateContent: vi.fn(async () => {
          ecoCalls++;
          if (ecoCalls === 1) throw err429;
          return {
            text: JSON.stringify({
              verbatim: 'Guten Tag',
              translation: '你好',
              language: 'de-DE',
            }),
          };
        }),
      },
    } as unknown as GoogleGenAI;
    const ecoRes = await transcribeAndTranslateWavEco({
      apiKey: 'k',
      wavBase64: 'AAA=',
      targetLanguage: '繁體中文',
      retryBaseDelayMs: 1,
      clientFactory: () => ecoClient,
    });
    expect(ecoCalls).toBe(2);
    expect(ecoRes.translatedText).toBe('你好');

    // translateUtteranceFast retry
    let transCalls = 0;
    const transClient = {
      models: {
        generateContent: vi.fn(async () => {
          transCalls++;
          if (transCalls === 1) throw err503;
          return { text: '測試翻譯成功' };
        }),
      },
    } as unknown as GoogleGenAI;
    const transOut = await translateUtteranceFast({
      apiKey: 'k',
      verbatimText: 'Test translation',
      targetLanguage: '繁體中文',
      recentContext: [],
      retryBaseDelayMs: 1,
      clientFactory: () => transClient,
    });
    expect(transCalls).toBe(2);
    expect(transOut).toBe('測試翻譯成功');

    // Mid-stream 503 recovery in streamStructuredSummary: resets accumulated text with onChunk('') then finishes
    let streamAttempt = 0;
    const summaryClient = {
      models: {
        generateContentStream: vi.fn(async () => {
          streamAttempt++;
          if (streamAttempt === 1) {
            async function* brokenGen() {
              yield { text: 'incomplete broken chunk' };
              throw err503;
            }
            return brokenGen();
          }
          async function* cleanGen() {
            yield { text: '### 💡 主要重點\n' };
            yield { text: '- Recovered cleanly' };
          }
          return cleanGen();
        }),
      },
    } as unknown as GoogleGenAI;

    const emittedChunks: string[] = [];
    const seg: TranscriptSegment = {
      id: 's1',
      timestampMs: 0,
      formattedTime: '00:00',
      verbatimText: 'Hello team',
      translatedText: '團隊好',
      translationStatus: 'done',
    };
    const finalSummary = await streamStructuredSummary({
      apiKey: 'k',
      segments: [seg],
      retryBaseDelayMs: 1,
      onChunk: (c) => emittedChunks.push(c),
      clientFactory: () => summaryClient,
    });
    expect(streamAttempt).toBe(2);
    expect(emittedChunks).toContain('');
    expect(emittedChunks.at(-1)).toBe('### 💡 主要重點\n- Recovered cleanly');
    expect(finalSummary).toBe('### 💡 主要重點\n- Recovered cleanly');
  });

  it('6. Prompt builders, customVocabulary injection, repair heuristics, JSON unescaping, and single-stream Q&A work across languages', async () => {
    const langs: TargetLanguage[] = ['繁體中文', 'English', '日本語', '한국어'];
    expect(buildSummaryPrompt('繁體中文')).toBe(SUMMARY_PROMPT);
    for (const lang of langs) {
      const prompt = buildSummaryPrompt(lang);
      expect(prompt).toContain('### 💡 主要重點');
      expect(prompt).toContain('### 📌 細節整理');
      expect(prompt).toContain('### 🔍 專有名詞');
    }
    expect(buildSummaryPrompt('English')).toContain('natural English');
    expect(buildSummaryPrompt('日本語')).toContain('自然な日本語');
    expect(buildSummaryPrompt('한국어')).toContain('한국어');

    // customVocabulary injected in translateUtteranceFast systemInstruction
    const capturedTransSystem: string[] = [];
    const vocabClient = {
      models: {
        generateContent: vi.fn(
          async (req: {
            contents: string;
            config?: { systemInstruction?: string };
          }) => {
            capturedTransSystem.push(req.config?.systemInstruction ?? '');
            return { text: '我們部署在 Kubernetes 上。' };
          }
        ),
      },
    } as unknown as GoogleGenAI;
    await translateUtteranceFast({
      apiKey: 'k',
      verbatimText: 'We deploy on Kubernetes.',
      targetLanguage: '繁體中文',
      customVocabulary: 'Kubernetes, FlashNote',
      recentContext: [],
      clientFactory: () => vocabClient,
    });
    expect(capturedTransSystem[0]).toContain('Kubernetes, FlashNote');

    // Repair heuristics: single German word flagged, short uppercase code exempted, German->English echo flagged
    expect(
      needsTranslationRepair('Entschuldigung', 'Entschuldigung', '繁體中文', 'de-DE')
    ).toBe(true);
    expect(needsTranslationRepair('OKR', 'OKR', '繁體中文', 'en-US')).toBe(false);
    expect(
      needsTranslationRepair(
        'Das ist ein gutes Beispiel für unser Team',
        'Das ist ein gutes Beispiel für unser Team',
        'English',
        'de-DE'
      )
    ).toBe(true);

    // Regex fallback unescaping in parseEcoUtteranceJson
    const truncatedJson =
      '{"verbatim":"Gr\\u00fc\\u00dfe\\nLine2","translation":"\\u4f60\\u597d\\n\\u4e16\\u754c","language":"de-DE"';
    const parsed = parseEcoUtteranceJson(truncatedJson);
    expect(parsed.verbatimText).toBe('Grüße\nLine2');
    expect(parsed.translatedText).toBe('你好\n世界');

    // streamFollowUpAnswer uses targetLanguage, excludes audioRetryPending, and avoids | 譯文: duplication
    const capturedQaPrompts: string[] = [];
    const capturedQaSystem: string[] = [];
    const qaClient = {
      models: {
        generateContentStream: vi.fn(
          async (req: {
            contents: string;
            config?: { systemInstruction?: string };
          }) => {
            capturedQaPrompts.push(req.contents);
            capturedQaSystem.push(req.config?.systemInstruction ?? '');
            async function* gen() {
              yield { text: 'Grounded answer in English' };
            }
            return gen();
          }
        ),
      },
    } as unknown as GoogleGenAI;

    await streamFollowUpAnswer({
      apiKey: 'k',
      targetLanguage: 'English',
      summaryMarkdown: '### 💡 主要重點\n- Summary',
      chatHistory: [],
      question: 'What was discussed?',
      segments: [
        {
          id: 'valid',
          timestampMs: 0,
          formattedTime: '00:00',
          verbatimText: 'Actual recorded utterance',
          translatedText: '實際錄音內容',
          translationStatus: 'done',
        },
        {
          id: 'failed-eco',
          timestampMs: 5000,
          formattedTime: '00:05',
          verbatimText: '（此段語音轉錄失敗，請點擊重試）',
          translatedText: '',
          translationStatus: 'error',
          audioRetryPending: true,
        },
      ],
      onChunk: () => {},
      clientFactory: () => qaClient,
    });

    expect(capturedQaSystem[0]).toContain('請以「English」');
    expect(capturedQaPrompts[0]).toContain('Actual recorded utterance');
    expect(capturedQaPrompts[0]).not.toContain('此段語音轉錄失敗');
    expect(capturedQaPrompts[0]).not.toContain('| 譯文:');
  });

  it('7. UsageMonitorStore computes per-model breakdown, updates dynamically on pricing edits, and resolves legacy labels', () => {
    usageMonitor.recordUsage({
      model: 'gemini-transcribe-live-1',
      inputTokens: 1000,
      outputTokens: 200,
      requestDelta: 1,
    });
    usageMonitor.recordUsage({
      model: 'gemini-helium',
      inputTokens: 500,
      outputTokens: 300,
      requestDelta: 1,
    });
    usageMonitor.recordUsage({
      model: 'gemini-3.5-transcribe-live',
      inputTokens: 400,
      outputTokens: 100,
      requestDelta: 1,
    });

    const snap = usageMonitor.getSnapshot();
    expect(snap.today.byModel['gemini-transcribe-live-1']?.totalTokens).toBe(1200);
    expect(snap.month.byModel['gemini-helium']?.totalTokens).toBe(800);
    expect(snap.all.byModel['gemini-3.5-transcribe-live']?.totalTokens).toBe(500);

    const beforeCost = snap.today.byModel['gemini-helium']?.usdCost ?? 0;
    usageMonitor.updateModelPricing('gemini-helium', {
      inputPerMillionUsd: 10,
      outputPerMillionUsd: 20,
    });
    const afterSnap = usageMonitor.getSnapshot();
    const expectedHeliumUsd = (500 * 10 + 300 * 20) / 1_000_000;
    expect(afterSnap.today.byModel['gemini-helium']?.usdCost).toBeCloseTo(
      expectedHeliumUsd,
      10
    );
    expect(afterSnap.today.byModel['gemini-helium']?.usdCost).not.toBe(beforeCost);

    expect(getTrackedModelLabel('gemini-helium')).toBe('Gemini Helium');
    expect(getTrackedModelLabel('gemini-4-hydrogen')).toBe('Gemini 4 Hydrogen');
    expect(getTrackedModelLabel('gemini-3.5-transcribe-live')).toBe(
      'Gemini 3.5 Transcribe Live (舊版)'
    );
  });

  it('8. MarkdownBlock safely renders rich Markdown features and exportShare handles deferred revoke & share outcomes', async () => {
    const richMd = [
      '## Main Title',
      '### Sub Heading',
      '#### Fourth Level',
      '',
      'Here is **bold**, *italic*, `inlineCode`, and <script>alert(1)</script>.',
      '',
      '> Quoted insight line',
      '',
      '1. First ordered',
      '   2. Nested sub ordered',
      '',
      '- Bullet one',
      '  - Sub bullet',
      '',
      '---',
      '',
      '```ts',
      'const x = 1 < 2;',
      '```',
      '',
      '| Item | Cost |',
      '| --- | --- |',
      '| Live | $0.05 |',
    ].join('\n');

    const html = renderToStaticMarkup(
      React.createElement(MarkdownBlock, { markdown: richMd })
    );

    expect(html).toContain('<h2>Main Title</h2>');
    expect(html).toContain('<h3>Sub Heading</h3>');
    expect(html).toContain('<h4>Fourth Level</h4>');
    expect(html).toContain('<strong>bold</strong>');
    expect(html).toContain('<em>italic</em>');
    expect(html).toContain('<code>inlineCode</code>');
    expect(html).toContain('<pre><code>const x = 1 &lt; 2;</code></pre>');
    expect(html).toContain('<blockquote>Quoted insight line</blockquote>');
    expect(html).toContain('<ol>');
    expect(html).toContain('<li class="md-sub-item">');
    expect(html).toContain('<hr/>');
    expect(html).toContain('<div class="md-table-wrap"><table>');
    expect(html).not.toContain('<script>');
    expect(html).toContain('&lt;script&gt;alert(1)&lt;/script&gt;');

    // downloadMarkdownFile defers URL.revokeObjectURL via setTimeout(1000)
    vi.useFakeTimers();
    const createUrlSpy = vi.fn(() => 'blob:mock-report');
    const revokeUrlSpy = vi.fn();
    vi.stubGlobal('URL', {
      createObjectURL: createUrlSpy,
      revokeObjectURL: revokeUrlSpy,
    });

    const sampleRecord: RecordingSessionRecord = {
      id: 'rec-1',
      title: 'Test Session',
      createdAt: Date.now(),
      durationMs: 12000,
      targetLanguage: '繁體中文',
      segments: [],
      summaryMarkdown: '### 💡 主要重點\n- Ok',
      chatMessages: [],
    };

    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});
    downloadMarkdownFile(sampleRecord);
    expect(anchorClickSpy).toHaveBeenCalledTimes(1);
    expect(createUrlSpy).toHaveBeenCalledTimes(1);
    expect(revokeUrlSpy).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1000);
    expect(revokeUrlSpy).toHaveBeenCalledWith('blob:mock-report');
    vi.useRealTimers();

    // shareOrCopyReport distinguishes AbortError ('cancelled') and clipboard failure ('failed')
    vi.stubGlobal('navigator', {
      share: vi.fn(async () => {
        const abortErr = new Error('User cancelled');
        abortErr.name = 'AbortError';
        throw abortErr;
      }),
    });
    await expect(shareOrCopyReport(sampleRecord)).resolves.toBe('cancelled');

    document.execCommand = vi.fn(() => false);
    vi.stubGlobal('navigator', {
      clipboard: {
        writeText: vi.fn(async () => {
          throw new Error('Permission denied');
        }),
      },
    });
    await expect(shareOrCopyReport(sampleRecord)).resolves.toBe('failed');
  });
});
