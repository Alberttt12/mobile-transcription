import { beforeEach, describe, expect, it } from 'vitest';
import type { GoogleGenAI, LiveCallbacks, LiveServerMessage, Session } from '@google/genai';
import {
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  translateUtteranceFast,
  verifyGeminiApiKey,
} from '../services/geminiTextService';
import {
  GeminiLiveTranscriber,
  LIVE_TRANSCRIBE_MODEL,
  LiveSocketUsageTracker,
} from '../services/liveTranscriber';
import {
  DEFAULT_MODEL_PRICING,
  DEFAULT_MONTHLY_BUDGET_USD,
  USAGE_LEDGER_STORAGE_KEY,
  UsageMonitorStore,
  extractGenerateContentUsage,
  formatLocalDateKey,
  formatTokenCount,
  formatUsd,
  usageMonitor,
} from '../services/usageMonitor';
import type { ApiTokenUsageDelta } from '../types/usage';

function createPcmBase64(byteLength: number): string {
  const bytes = new Uint8Array(byteLength);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

describe('UsageMonitorStore: USD Calculation, Period Bucketing, Budget Alerts & Recalculation', () => {
  beforeEach(() => {
    localStorage.clear();
    usageMonitor.reloadFromStorage();
  });

  it('calculates exact USD costs using official Dec 2026 rates across all 3 models and recalculates immediately on pricing edits', () => {
    const store = new UsageMonitorStore();
    const now = new Date(2026, 11, 10, 14, 0, 0);

    // 1. Live: 1,000,000 in ($3.50) + 100,000 out ($2.10) = $5.60
    store.recordUsage(
      {
        model: 'gemini-3.5-transcribe-live',
        inputTokens: 1_000_000,
        outputTokens: 100_000,
        requestDelta: 1,
      },
      now
    );

    // 2. Flash-Lite: 1,000,000 in ($0.30) + 200,000 out ($0.50) = $0.80
    store.recordUsage(
      {
        model: 'gemini-3.5-flash-lite',
        inputTokens: 1_000_000,
        outputTokens: 200_000,
        requestDelta: 2,
      },
      now
    );

    // 3. Gemini 4 Hydrogen: 500,000 in ($0.75) + 100,000 out ($0.75) = $1.50
    store.recordUsage(
      {
        model: 'gemini-4-hydrogen',
        inputTokens: 500_000,
        outputTokens: 100_000,
        requestDelta: 1,
      },
      now
    );

    const initialSnap = store.getSnapshot(now);
    expect(initialSnap.today.inputTokens).toBe(2_500_000);
    expect(initialSnap.today.outputTokens).toBe(400_000);
    expect(initialSnap.today.totalTokens).toBe(2_900_000);
    expect(initialSnap.today.requestCount).toBe(4);
    expect(initialSnap.today.usdCost).toBeCloseTo(7.9, 6);
    expect(initialSnap.month.usdCost).toBeCloseTo(7.9, 6);
    expect(initialSnap.all.usdCost).toBeCloseTo(7.9, 6);
    expect(initialSnap.config.monthlyBudgetUsd).toBe(DEFAULT_MONTHLY_BUDGET_USD);
    expect(initialSnap.budgetStatus).toBe('normal');

    // Update Flash-Lite rates -> historical today / month / all costs recalculate immediately
    store.updateModelPricing('gemini-3.5-flash-lite', {
      inputPerMillionUsd: 1.0, // +$0.70
      outputPerMillionUsd: 5.0, // +$0.50 (new Flash-Lite = $2.00 instead of $0.80 -> +$1.20 total = $9.10)
    });

    const updatedSnap = store.getSnapshot(now);
    expect(updatedSnap.today.usdCost).toBeCloseTo(9.1, 6);
    expect(updatedSnap.month.usdCost).toBeCloseTo(9.1, 6);
    expect(updatedSnap.all.usdCost).toBeCloseTo(9.1, 6);
    expect(updatedSnap.budgetPercent).toBeCloseTo(91, 4);
    expect(updatedSnap.budgetStatus).toBe('warning');

    // Reset pricing back to official defaults -> historical USD returns to $7.90
    store.resetPricingToDefaults();
    const restoredSnap = store.getSnapshot(now);
    expect(restoredSnap.config.pricing).toEqual(DEFAULT_MODEL_PRICING);
    expect(restoredSnap.all.usdCost).toBeCloseTo(7.9, 6);
    expect(restoredSnap.budgetStatus).toBe('normal');
  });

  it('buckets usage accurately by local calendar day/month and folds >400 day history into archivedByModel', () => {
    const store = new UsageMonitorStore();

    const prevMonth = new Date(2026, 10, 28, 22, 0, 0); // Nov 28, 2026
    const earlierSameMonth = new Date(2026, 11, 5, 9, 30, 0); // Dec 5, 2026
    const today = new Date(2026, 11, 10, 23, 55, 0); // Dec 10, 2026 local night

    store.recordUsage(
      { model: 'gemini-3.5-flash-lite', inputTokens: 1_000_000, outputTokens: 0, requestDelta: 1 },
      prevMonth
    );
    store.recordUsage(
      { model: 'gemini-3.5-flash-lite', inputTokens: 2_000_000, outputTokens: 0, requestDelta: 1 },
      earlierSameMonth
    );
    store.recordUsage(
      { model: 'gemini-3.5-flash-lite', inputTokens: 500_000, outputTokens: 0, requestDelta: 1 },
      today
    );

    const snap = store.getSnapshot(today);
    expect(formatLocalDateKey(today)).toBe('2026-12-10');
    expect(snap.today.inputTokens).toBe(500_000);
    expect(snap.today.usdCost).toBeCloseTo(0.15, 6);

    expect(snap.month.inputTokens).toBe(2_500_000);
    expect(snap.month.usdCost).toBeCloseTo(0.75, 6);

    expect(snap.all.inputTokens).toBe(3_500_000);
    expect(snap.all.usdCost).toBeCloseTo(1.05, 6);
    expect(snap.all.requestCount).toBe(3);

    // Seed 405 historical days and trigger a new write to verify pruning preserves cumulative totals
    for (let i = 0; i < 405; i++) {
      const oldDate = new Date(2024, 0, 1 + i, 12, 0, 0);
      store.recordUsage(
        { model: 'gemini-3.5-flash-lite', inputTokens: 1000, outputTokens: 0, requestDelta: 1 },
        oldDate
      );
    }

    const rawLedger = JSON.parse(localStorage.getItem(USAGE_LEDGER_STORAGE_KEY) || '{}') as {
      daily: Record<string, unknown>;
      archivedRequestCount: number;
    };
    expect(Object.keys(rawLedger.daily).length).toBeLessThanOrEqual(400);
    expect(rawLedger.archivedRequestCount).toBeGreaterThan(0);

    const postPruneSnap = store.getSnapshot(today);
    expect(postPruneSnap.all.inputTokens).toBe(3_500_000 + 405_000);
    expect(postPruneSnap.all.requestCount).toBe(3 + 405);
  });

  it('evaluates budget threshold states (<80% normal, 80-99.9% warning, >=100% exceeded, 0 disabled) and preserves config across resetUsageLedger', () => {
    const store = new UsageMonitorStore();
    const now = new Date(2026, 11, 10, 10, 0, 0);

    // Exact $4.00 (10M input * $0.30/1M + 400k output * $2.50/1M) out of $10.00 => 40% normal
    store.recordUsage(
      { model: 'gemini-3.5-flash-lite', inputTokens: 10_000_000, outputTokens: 400_000, requestDelta: 1 },
      now
    );
    expect(store.getSnapshot(now).budgetStatus).toBe('normal');

    // Lower budget to $5.00 => $4.00 / $5.00 = 80% warning
    store.updateMonthlyBudget(5);
    expect(store.getSnapshot(now).budgetPercent).toBeCloseTo(80, 6);
    expect(store.getSnapshot(now).budgetStatus).toBe('warning');

    // Lower budget to $4.00 => $4.00 / $4.00 = 100% exceeded
    store.updateMonthlyBudget(4);
    expect(store.getSnapshot(now).budgetPercent).toBeCloseTo(100, 6);
    expect(store.getSnapshot(now).budgetStatus).toBe('exceeded');

    // Budget 0 disables alerts
    store.updateMonthlyBudget(0);
    expect(store.getSnapshot(now).budgetPercent).toBe(0);
    expect(store.getSnapshot(now).budgetStatus).toBe('normal');

    // Custom pricing + budget persist after resetUsageLedger() and reloadFromStorage()
    store.updateMonthlyBudget(25);
    store.updateModelPricing('gemini-4-hydrogen', { inputPerMillionUsd: 2.25 });
    store.resetUsageLedger();

    const clearedSnap = store.getSnapshot(now);
    expect(clearedSnap.today.totalTokens).toBe(0);
    expect(clearedSnap.month.usdCost).toBe(0);
    expect(clearedSnap.all.totalTokens).toBe(0);
    expect(clearedSnap.config.monthlyBudgetUsd).toBe(25);
    expect(clearedSnap.config.pricing['gemini-4-hydrogen'].inputPerMillionUsd).toBe(2.25);

    store.reloadFromStorage();
    const reloadedSnap = store.getSnapshot(now);
    expect(reloadedSnap.all.totalTokens).toBe(0);
    expect(reloadedSnap.config.monthlyBudgetUsd).toBe(25);
    expect(reloadedSnap.config.pricing['gemini-4-hydrogen'].inputPerMillionUsd).toBe(2.25);
  });

  it('formats USD and token counts cleanly for pill and full overview modes', () => {
    expect(formatUsd(0, 'pill')).toBe('$0.00');
    expect(formatUsd(-1, 'full')).toBe('$0.00');
    expect(formatUsd(Number.NaN, 'pill')).toBe('$0.00');
    expect(formatUsd(0.00042, 'pill')).toBe('$0.0004');
    expect(formatUsd(0.1256, 'pill')).toBe('$0.126');
    expect(formatUsd(1.256, 'pill')).toBe('$1.26');
    expect(formatUsd(0.1256, 'full')).toBe('$0.1256');
    expect(formatUsd(12.345, 'full')).toBe('$12.35');

    expect(formatTokenCount(999, true)).toBe('999');
    expect(formatTokenCount(1250, true)).toBe('1.3K');
    expect(formatTokenCount(12500, true)).toBe('13K');
    expect(formatTokenCount(1_500_000, true)).toBe('1.50M');
    expect(formatTokenCount(12345, false)).toBe('12,345');
  });
});

describe('REST & Streaming Usage Instrumentation', () => {
  beforeEach(() => {
    localStorage.clear();
    usageMonitor.reloadFromStorage();
  });

  it('extracts thoughtsTokenCount as output tokens and supports snake_case usageMetadata', () => {
    expect(
      extractGenerateContentUsage({
        promptTokenCount: 120,
        candidatesTokenCount: 30,
        thoughtsTokenCount: 15,
        totalTokenCount: 165,
      })
    ).toEqual({ inputTokens: 120, outputTokens: 45 });

    expect(
      extractGenerateContentUsage({
        prompt_token_count: 80,
        response_token_count: 20,
        thoughts_token_count: 5,
      })
    ).toEqual({ inputTokens: 80, outputTokens: 25 });

    expect(extractGenerateContentUsage(undefined)).toBeNull();
    expect(extractGenerateContentUsage({ totalTokenCount: 0 })).toBeNull();
  });

  it('records usage across verifyGeminiApiKey, eco, fast translation, and deduplicates multi-chunk streaming usage', async () => {
    const mockClient = {
      models: {
        generateContent: async (req: { model: string }) => {
          if (req.model === 'gemini-3.5-flash-lite') {
            return {
              text: '{"verbatim":"Hello","translation":"哈囉","language":"en-US"}',
              usageMetadata: {
                promptTokenCount: 300,
                candidatesTokenCount: 40,
                thoughtsTokenCount: 10,
              },
            };
          }
          return { text: '' };
        },
        generateContentStream: async () => {
          async function* gen() {
            yield {
              text: '第一段 ',
              usageMetadata: {
                promptTokenCount: 500,
                candidatesTokenCount: 20,
                thoughtsTokenCount: 10,
              },
            };
            yield {
              text: '第二段',
              usageMetadata: {
                promptTokenCount: 500,
                candidatesTokenCount: 60,
                thoughtsTokenCount: 30,
              },
            };
          }
          return gen();
        },
      },
    } as unknown as GoogleGenAI;

    await verifyGeminiApiKey('test-key', { clientFactory: () => mockClient });
    await transcribeAndTranslateWavEco({
      apiKey: 'test-key',
      wavBase64: 'AAAA',
      targetLanguage: '繁體中文',
      clientFactory: () => mockClient,
    });
    await translateUtteranceFast({
      apiKey: 'test-key',
      verbatimText: 'Hello',
      targetLanguage: '繁體中文',
      recentContext: [],
      clientFactory: () => mockClient,
    });

    await streamStructuredSummary({
      apiKey: 'test-key',
      segments: [
        {
          id: '1',
          timestampMs: 0,
          formattedTime: '00:00',
          verbatimText: 'Hello',
          translatedText: '哈囉',
          translationStatus: 'done',
        },
      ],
      onChunk: () => {},
      clientFactory: () => mockClient,
    });

    await streamFollowUpAnswer({
      apiKey: 'test-key',
      segments: [],
      summaryMarkdown: '',
      chatHistory: [],
      question: 'Hi?',
      onChunk: () => {},
      clientFactory: () => mockClient,
    });

    const snap = usageMonitor.getSnapshot();
    // 3 flash-lite calls * (300 in, 50 out) + 2 hydrogen streams * (500 in, 90 out)
    expect(snap.today.inputTokens).toBe(3 * 300 + 2 * 500);
    expect(snap.today.outputTokens).toBe(3 * 50 + 2 * 90);
    expect(snap.today.requestCount).toBe(5);
    expect(snap.today.usdCost).toBeGreaterThan(0);
  });
});

describe('LiveSocketUsageTracker & GeminiLiveTranscriber Live Metering', () => {
  it('handles cumulative and per-turn server usageMetadata monotonically without double-counting', () => {
    const deltas: ApiTokenUsageDelta[] = [];
    const tracker = new LiveSocketUsageTracker((d) => deltas.push(d));

    tracker.recordSessionOpened();
    tracker.recordServerUsage({ promptTokenCount: 100, responseTokenCount: 20 });
    // Cumulative reading
    tracker.recordServerUsage({ promptTokenCount: 250, responseTokenCount: 55 });
    // Smaller reading (per-turn or server reset)
    tracker.recordServerUsage({ promptTokenCount: 80, responseTokenCount: 15 });

    const totalIn = deltas.reduce((s, d) => s + d.inputTokens, 0);
    const totalOut = deltas.reduce((s, d) => s + d.outputTokens, 0);
    expect(totalIn).toBe(250 + 80);
    expect(totalOut).toBe(55 + 15);
    expect(deltas.some((d) => d.isEstimated === true)).toBe(false);
  });

  it('estimates PCM 25 tokens/sec and reconciles smoothly when server usageMetadata arrives later', () => {
    const deltas: ApiTokenUsageDelta[] = [];
    const tracker = new LiveSocketUsageTracker((d) => deltas.push(d));

    // Send 10 chunks of 3,200 bytes = 32,000 bytes (1 second => 25 input tokens)
    const chunk100ms = createPcmBase64(3200);
    for (let i = 0; i < 10; i++) {
      tracker.recordPcmChunk(chunk100ms);
    }
    tracker.recordFinalTranscript('Hello world');

    let totalIn = deltas.reduce((s, d) => s + d.inputTokens, 0);
    let totalOut = deltas.reduce((s, d) => s + d.outputTokens, 0);
    expect(totalIn).toBe(25);
    expect(totalOut).toBeGreaterThanOrEqual(3);
    expect(deltas.some((d) => d.isEstimated === true)).toBe(true);

    // Server arrives with authoritative total (e.g. 30 input tokens, 6 output tokens)
    // Should ONLY add the remaining delta (5 in, 6-outDelta) without double counting!
    tracker.recordServerUsage({ promptTokenCount: 30, responseTokenCount: 6 });

    totalIn = deltas.reduce((s, d) => s + d.inputTokens, 0);
    totalOut = deltas.reduce((s, d) => s + d.outputTokens, 0);
    expect(totalIn).toBe(30);
    expect(totalOut).toBe(6);

    // Flush should be a no-op once sawServerUsage is true
    const countBeforeFlush = deltas.length;
    tracker.flush();
    expect(deltas.length).toBe(countBeforeFlush);
  });

  it('tracks standalone usageMetadata frames and preserves totals across 9m15s proactive socket rotation', async () => {
    const capturedCallbacks: LiveCallbacks[] = [];
    const mockClient = {
      live: {
        connect: async (params: { callbacks: LiveCallbacks }) => {
          capturedCallbacks.push(params.callbacks);
          const session = {
            sendRealtimeInput: () => {},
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

    const deltas: ApiTokenUsageDelta[] = [];
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      rotateIntervalMs: 70,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onUsage: (d) => deltas.push(d),
        onError: () => {},
      },
    });

    await transcriber.connect();
    // Standalone usageMetadata frame (no serverContent) on socket 1
    capturedCallbacks[0].onmessage({
      usageMetadata: { promptTokenCount: 400, responseTokenCount: 50 },
    } as unknown as LiveServerMessage);

    // Wait for proactive rotation to open socket 2
    await new Promise((r) => setTimeout(r, 120));
    expect(capturedCallbacks.length).toBeGreaterThanOrEqual(2);

    // Send audio & receive server metadata on socket 2
    transcriber.sendPcmChunk(createPcmBase64(3200));
    capturedCallbacks[1].onmessage({
      serverContent: {
        inputTranscription: { text: 'Rotated segment', languageCode: 'en-US' },
      },
      usageMetadata: { promptTokenCount: 150, responseTokenCount: 25 },
    } as unknown as LiveServerMessage);

    await transcriber.stopAndFlush();

    const totalIn = deltas.reduce((s, d) => s + d.inputTokens, 0);
    const totalOut = deltas.reduce((s, d) => s + d.outputTokens, 0);
    const totalReq = deltas.reduce((s, d) => s + (d.requestDelta ?? 0), 0);

    expect(deltas.every((d) => d.model === LIVE_TRANSCRIBE_MODEL)).toBe(true);
    expect(totalIn).toBe(550);
    expect(totalOut).toBe(75);
    expect(totalReq).toBeGreaterThanOrEqual(2);
  });
});
