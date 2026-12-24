import { describe, expect, it, beforeEach, vi } from 'vitest';
import { ThinkingLevel } from '@google/genai';
import {
  DEFAULT_GEMINI_API_VERSION,
  DEFAULT_GEMINI_MODELS,
  LEGACY_TRANSCRIBE_LIVE_MODEL,
  getGeminiModelDefaultPricing,
  getGeminiModelDisplayName,
  resolveFastThinkingLevel,
  resolveGeminiConfig,
  supportsMinimalThinking,
} from '../config/geminiConfig';
import {
  verifyGeminiApiKey,
  streamStructuredSummary,
  type GenAIClientFactory,
} from '../services/geminiTextService';
import { UsageMonitorStore } from '../services/usageMonitor';

describe('geminiConfig resolution and compatibility helpers', () => {
  it('returns latest GA defaults and v1beta when env overrides are absent', () => {
    const config = resolveGeminiConfig({});

    expect(config.models).toEqual({
      liveTranscribe: 'gemini-transcribe-live-1',
      batchTranscribe: 'gemini-transcribe-1',
      fastText: 'gemini-3.5-flash-lite',
      summaryAndQa: 'gemini-helium',
    });
    expect(config.models).toEqual(DEFAULT_GEMINI_MODELS);
    expect(config.apiVersion).toBe(DEFAULT_GEMINI_API_VERSION);
    expect(config.apiVersion).toBe('v1beta');
    expect(config.defaultApiKey).toBe('');
  });

  it('applies trimmed VITE_GEMINI_* overrides and ignores blank strings', () => {
    const config = resolveGeminiConfig({
      VITE_GEMINI_LIVE_TRANSCRIBE_MODEL: '  gemini-transcribe-live-2  ',
      VITE_GEMINI_BATCH_TRANSCRIBE_MODEL: '   ',
      VITE_GEMINI_FAST_MODEL: 'gemini-3.8-flash',
      VITE_GEMINI_SUMMARY_MODEL: ' gemini-4-neon ',
      VITE_GEMINI_API_VERSION: '  ',
      VITE_GEMINI_API_KEY: '  AIzaTestLocalKey  ',
    });

    expect(config.models).toEqual({
      liveTranscribe: 'gemini-transcribe-live-2',
      batchTranscribe: DEFAULT_GEMINI_MODELS.batchTranscribe,
      fastText: 'gemini-3.8-flash',
      summaryAndQa: 'gemini-4-neon',
    });
    expect(config.apiVersion).toBe('v1beta');
    expect(config.defaultApiKey).toBe('AIzaTestLocalKey');
  });

  it('detects minimal thinking compatibility accurately across Gemini model families', () => {
    expect(supportsMinimalThinking('gemini-3.5-flash-lite')).toBe(true);
    expect(resolveFastThinkingLevel('gemini-3.5-flash-lite')).toBe(
      ThinkingLevel.MINIMAL
    );

    expect(supportsMinimalThinking('gemini-helium')).toBe(true);
    expect(resolveFastThinkingLevel('gemini-helium')).toBe(ThinkingLevel.MINIMAL);

    expect(supportsMinimalThinking('gemini-3.8-flash')).toBe(false);
    expect(resolveFastThinkingLevel('gemini-3.8-flash')).toBe(ThinkingLevel.LOW);

    expect(supportsMinimalThinking('gemini-4-hydrogen')).toBe(false);
    expect(resolveFastThinkingLevel('gemini-4-hydrogen')).toBe(ThinkingLevel.LOW);

    expect(supportsMinimalThinking('gemini-4-neon')).toBe(false);
    expect(resolveFastThinkingLevel('gemini-4-neon')).toBe(ThinkingLevel.LOW);
  });

  it('provides display names and default pricing for known and custom models', () => {
    expect(getGeminiModelDisplayName('gemini-helium')).toBe('Gemini Helium');
    expect(getGeminiModelDisplayName('gemini-4-hydrogen')).toBe('Gemini 4 Hydrogen');
    expect(getGeminiModelDisplayName('gemini-4-neon')).toBe('Gemini 4 Neon');
    expect(getGeminiModelDisplayName(LEGACY_TRANSCRIBE_LIVE_MODEL)).toContain('舊版');
    expect(getGeminiModelDisplayName('gemini-custom-preview')).toBe(
      'gemini-custom-preview'
    );

    expect(getGeminiModelDefaultPricing('gemini-4-neon')).toEqual({
      inputPerMillionUsd: 3.0,
      outputPerMillionUsd: 15.0,
    });
    expect(getGeminiModelDefaultPricing('gemini-unknown-experimental')).toEqual({
      inputPerMillionUsd: 1.5,
      outputPerMillionUsd: 7.5,
    });
  });
});

describe('Gemini API compatibility hardening', () => {
  it('verifyGeminiApiKey uses safe maxOutputTokens >= 16 and honors timeoutMs', async () => {
    const generateContent = vi.fn().mockResolvedValue({
      text: 'OK',
      usageMetadata: {
        promptTokenCount: 4,
        candidatesTokenCount: 2,
      },
    });
    const clientFactory: GenAIClientFactory = () =>
      ({
        models: {
          generateContent,
        },
      }) as unknown as ReturnType<GenAIClientFactory>;

    const onUsage = vi.fn();
    await verifyGeminiApiKey('test-key', {
      clientFactory,
      onUsage,
      timeoutMs: 500,
    });

    expect(generateContent).toHaveBeenCalledTimes(1);
    const req = generateContent.mock.calls[0]?.[0];
    expect(req.model).toBe(DEFAULT_GEMINI_MODELS.fastText);
    expect(req.config.maxOutputTokens).toBeGreaterThanOrEqual(16);
    expect(req.config.thinkingConfig?.thinkingLevel).toBe(ThinkingLevel.MINIMAL);
    expect(onUsage).toHaveBeenCalledTimes(1);

    const hangingFactory: GenAIClientFactory = () =>
      ({
        models: {
          generateContent: () => new Promise(() => {}),
        },
      }) as unknown as ReturnType<GenAIClientFactory>;

    await expect(
      verifyGeminiApiKey('test-key', {
        clientFactory: hangingFactory,
        timeoutMs: 15,
      })
    ).rejects.toThrow();
  });

  it('streamStructuredSummary omits abortSignal when absent and forwards it when present', async () => {
    const calls: Array<Record<string, unknown>> = [];
    const clientFactory: GenAIClientFactory = () =>
      ({
        models: {
          generateContentStream: async (req: Record<string, unknown>) => {
            calls.push(req);
            async function* stream() {
              yield {
                text: '摘要內容',
                usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 },
              };
            }
            return stream();
          },
        },
      }) as unknown as ReturnType<GenAIClientFactory>;

    const chunksA: string[] = [];
    await streamStructuredSummary({
      apiKey: 'test-key',
      segments: [
        {
          id: 'seg-1',
          timestampMs: 0,
          formattedTime: '[00:00]',
          verbatimText: 'Hello team',
          translatedText: '大家好',
          translationStatus: 'done',
        },
      ],
      onChunk: (c) => chunksA.push(c),
      clientFactory,
    });

    expect(chunksA.join('')).toBe('摘要內容');
    const firstConfig = calls[0]?.config as Record<string, unknown>;
    expect(firstConfig).toEqual({
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      systemInstruction: expect.any(String),
    });
    expect('abortSignal' in firstConfig).toBe(false);

    const controller = new AbortController();
    await streamStructuredSummary({
      apiKey: 'test-key',
      segments: [
        {
          id: 'seg-1',
          timestampMs: 0,
          formattedTime: '[00:00]',
          verbatimText: 'Hello team',
          translatedText: '大家好',
          translationStatus: 'done',
        },
      ],
      onChunk: () => {},
      signal: controller.signal,
      clientFactory,
    });

    const secondConfig = calls[1]?.config as Record<string, unknown>;
    expect(secondConfig.abortSignal).toBe(controller.signal);
  });
});

describe('UsageMonitorStore model flexibility and legacy ledger support', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it('tracks custom/overridden Gemini models and retains legacy gemini-3.5-transcribe-live totals', () => {
    const store = new UsageMonitorStore();
    const now = new Date(2026, 11, 18, 12, 0, 0);

    store.updateModelPricing('gemini-4-neon', {
      inputPerMillionUsd: 3.0,
      outputPerMillionUsd: 15.0,
    });

    store.recordUsage(
      {
        model: 'gemini-4-neon',
        inputTokens: 1_000_000,
        outputTokens: 100_000,
        requestDelta: 1,
      },
      now
    );

    store.recordUsage(
      {
        model: LEGACY_TRANSCRIBE_LIVE_MODEL,
        inputTokens: 100_000,
        outputTokens: 10_000,
        requestDelta: 1,
      },
      now
    );

    const snapshot = store.getSnapshot(now);
    expect(snapshot.today.inputTokens).toBe(1_100_000);
    expect(snapshot.today.outputTokens).toBe(110_000);
    // neon: $3.00 + $1.50 = $4.50; legacy 3.5-transcribe-live: $0.35 + $0.21 = $0.56 => $5.06
    expect(snapshot.today.byModel['gemini-4-neon']?.usdCost).toBeCloseTo(4.5, 5);
    expect(
      snapshot.today.byModel[LEGACY_TRANSCRIBE_LIVE_MODEL]?.usdCost
    ).toBeCloseTo(0.56, 5);
    expect(snapshot.today.usdCost).toBeCloseTo(5.06, 5);

    store.reloadFromStorage();
    const reloaded = store.getSnapshot(now);
    expect(reloaded.today.usdCost).toBeCloseTo(5.06, 5);
  });
});
