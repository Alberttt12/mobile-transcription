import type {
  ApiTokenUsageDelta,
  BudgetStatus,
  ModelPricingMap,
  ModelPricingRate,
  ModelTokenCounts,
  ModelUsageBreakdownItem,
  TrackedModelId,
  ActiveTrackedModelId,
  UsageDayBucket,
  UsageLedgerData,
  UsageMonitorConfig,
  UsagePeriodSummary,
  UsageSnapshot,
} from '../types/usage';

export const USAGE_LEDGER_STORAGE_KEY = 'flashnote_token_usage_ledger_v1';
export const USAGE_CONFIG_STORAGE_KEY = 'flashnote_token_usage_config_v1';

export const DEFAULT_MONTHLY_BUDGET_USD = 10;

export const DEFAULT_MODEL_PRICING: ModelPricingMap = {
  'gemini-transcribe-live-1': {
    inputPerMillionUsd: 2.5,
    outputPerMillionUsd: 15.0,
  },
  'gemini-transcribe-1': {
    inputPerMillionUsd: 1.25,
    outputPerMillionUsd: 7.5,
  },
  'gemini-3.5-transcribe-live': {
    inputPerMillionUsd: 3.5,
    outputPerMillionUsd: 21.0,
  },
  'gemini-3.5-flash-lite': {
    inputPerMillionUsd: 0.3,
    outputPerMillionUsd: 2.5,
  },
  'gemini-4-hydrogen': {
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  },
};

export const TRACKED_MODEL_META: ReadonlyArray<{
  id: ActiveTrackedModelId;
  label: string;
  roleHint: string;
}> = [
  {
    id: 'gemini-transcribe-live-1',
    label: 'Gemini Transcribe Live 1',
    roleHint: '極速即時語音串流（音訊輸入 / 文字輸出）',
  },
  {
    id: 'gemini-transcribe-1',
    label: 'Gemini Transcribe 1',
    roleHint: '短錄音／斷線救援轉錄（音訊輸入 / 文字輸出）',
  },
  {
    id: 'gemini-3.5-flash-lite',
    label: 'Gemini 3.5 Flash-Lite',
    roleHint: '超省轉譯・逐句翻譯・連線測試',
  },
  {
    id: 'gemini-4-hydrogen',
    label: 'Gemini 4 Hydrogen',
    roleHint: '重點總結・AI 追問',
  },
];

export function getTrackedModelLabel(model: TrackedModelId): string {
  return (
    TRACKED_MODEL_META.find((m) => m.id === model)?.label ??
    'Gemini 3.5 Transcribe Live (舊版)'
  );
}

const TRACKED_MODEL_IDS: ReadonlyArray<TrackedModelId> = [
  'gemini-transcribe-live-1',
  'gemini-transcribe-1',
  'gemini-3.5-transcribe-live',
  'gemini-3.5-flash-lite',
  'gemini-4-hydrogen',
];

const MAX_DAILY_BUCKETS = 400;

function isTrackedModelId(value: string): value is TrackedModelId {
  return (
    value === 'gemini-transcribe-live-1' ||
    value === 'gemini-transcribe-1' ||
    value === 'gemini-3.5-transcribe-live' ||
    value === 'gemini-3.5-flash-lite' ||
    value === 'gemini-4-hydrogen'
  );
}

function cloneDefaultPricing(): ModelPricingMap {
  return {
    'gemini-transcribe-live-1': { ...DEFAULT_MODEL_PRICING['gemini-transcribe-live-1'] },
    'gemini-transcribe-1': { ...DEFAULT_MODEL_PRICING['gemini-transcribe-1'] },
    'gemini-3.5-transcribe-live': { ...DEFAULT_MODEL_PRICING['gemini-3.5-transcribe-live'] },
    'gemini-3.5-flash-lite': { ...DEFAULT_MODEL_PRICING['gemini-3.5-flash-lite'] },
    'gemini-4-hydrogen': { ...DEFAULT_MODEL_PRICING['gemini-4-hydrogen'] },
  };
}

function cloneConfig(config: UsageMonitorConfig): UsageMonitorConfig {
  return {
    monthlyBudgetUsd: config.monthlyBudgetUsd,
    pricing: {
      'gemini-transcribe-live-1': { ...config.pricing['gemini-transcribe-live-1'] },
      'gemini-transcribe-1': { ...config.pricing['gemini-transcribe-1'] },
      'gemini-3.5-transcribe-live': { ...config.pricing['gemini-3.5-transcribe-live'] },
      'gemini-3.5-flash-lite': { ...config.pricing['gemini-3.5-flash-lite'] },
      'gemini-4-hydrogen': { ...config.pricing['gemini-4-hydrogen'] },
    },
  };
}

function createEmptyLedger(): UsageLedgerData {
  return {
    version: 1,
    daily: {},
    archivedByModel: {},
    archivedRequestCount: 0,
    updatedAt: Date.now(),
  };
}

function createDefaultConfig(): UsageMonitorConfig {
  return {
    monthlyBudgetUsd: DEFAULT_MONTHLY_BUDGET_USD,
    pricing: cloneDefaultPricing(),
  };
}

function sanitizeNonNegInt(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return 0;
  }
  return Math.round(value);
}

function sanitizeNonNegNumber(value: unknown, fallback: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    return fallback;
  }
  return value;
}

function sanitizeModelTokenCountsMap(
  raw: unknown
): Partial<Record<TrackedModelId, ModelTokenCounts>> {
  const result: Partial<Record<TrackedModelId, ModelTokenCounts>> = {};
  if (!raw || typeof raw !== 'object') return result;
  const obj = raw as Record<string, unknown>;
  for (const modelId of TRACKED_MODEL_IDS) {
    const entry = obj[modelId];
    if (entry && typeof entry === 'object') {
      const counts = entry as Record<string, unknown>;
      const inputTokens = sanitizeNonNegInt(counts['inputTokens']);
      const outputTokens = sanitizeNonNegInt(counts['outputTokens']);
      if (inputTokens > 0 || outputTokens > 0) {
        result[modelId] = { inputTokens, outputTokens };
      }
    }
  }
  return result;
}

function readSafeStorage(): Storage | null {
  try {
    if (typeof globalThis.localStorage !== 'undefined') {
      return globalThis.localStorage;
    }
  } catch {
    // Ignore unavailable localStorage
  }
  return null;
}

function loadLedgerFromStorage(): UsageLedgerData {
  const storage = readSafeStorage();
  if (!storage) return createEmptyLedger();
  try {
    const raw = storage.getItem(USAGE_LEDGER_STORAGE_KEY);
    if (!raw) return createEmptyLedger();
    const parsed = JSON.parse(raw) as Partial<UsageLedgerData>;
    if (!parsed || typeof parsed !== 'object') return createEmptyLedger();

    const daily: Record<string, UsageDayBucket> = {};
    if (parsed.daily && typeof parsed.daily === 'object') {
      for (const [dateKey, rawBucket] of Object.entries(parsed.daily)) {
        if (!/^\d{4}-\d{2}-\d{2}$/.test(dateKey)) continue;
        if (!rawBucket || typeof rawBucket !== 'object') continue;
        const bucketObj = rawBucket as Partial<UsageDayBucket>;
        const byModel = sanitizeModelTokenCountsMap(bucketObj.byModel);
        const requestCount = sanitizeNonNegInt(bucketObj.requestCount);
        if (Object.keys(byModel).length > 0 || requestCount > 0) {
          daily[dateKey] = { byModel, requestCount };
        }
      }
    }

    return {
      version: 1,
      daily,
      archivedByModel: sanitizeModelTokenCountsMap(parsed.archivedByModel),
      archivedRequestCount: sanitizeNonNegInt(parsed.archivedRequestCount),
      updatedAt:
        typeof parsed.updatedAt === 'number' && Number.isFinite(parsed.updatedAt)
          ? parsed.updatedAt
          : Date.now(),
    };
  } catch {
    return createEmptyLedger();
  }
}

function saveLedgerToStorage(ledger: UsageLedgerData): void {
  const storage = readSafeStorage();
  if (!storage) return;
  try {
    storage.setItem(USAGE_LEDGER_STORAGE_KEY, JSON.stringify(ledger));
  } catch {
    // Ignore storage quota / security errors
  }
}

function loadConfigFromStorage(): UsageMonitorConfig {
  const storage = readSafeStorage();
  if (!storage) return createDefaultConfig();
  try {
    const raw = storage.getItem(USAGE_CONFIG_STORAGE_KEY);
    if (!raw) return createDefaultConfig();
    const parsed = JSON.parse(raw) as Partial<UsageMonitorConfig>;
    if (!parsed || typeof parsed !== 'object') return createDefaultConfig();

    const pricing = cloneDefaultPricing();
    if (parsed.pricing && typeof parsed.pricing === 'object') {
      const rawPricing = parsed.pricing as Record<string, unknown>;
      for (const modelId of TRACKED_MODEL_IDS) {
        const rawRate = rawPricing[modelId];
        if (rawRate && typeof rawRate === 'object') {
          const rateObj = rawRate as Record<string, unknown>;
          pricing[modelId] = {
            inputPerMillionUsd: sanitizeNonNegNumber(
              rateObj['inputPerMillionUsd'],
              DEFAULT_MODEL_PRICING[modelId].inputPerMillionUsd
            ),
            outputPerMillionUsd: sanitizeNonNegNumber(
              rateObj['outputPerMillionUsd'],
              DEFAULT_MODEL_PRICING[modelId].outputPerMillionUsd
            ),
          };
        }
      }
    }

    return {
      monthlyBudgetUsd: sanitizeNonNegNumber(
        parsed.monthlyBudgetUsd,
        DEFAULT_MONTHLY_BUDGET_USD
      ),
      pricing,
    };
  } catch {
    return createDefaultConfig();
  }
}

function saveConfigToStorage(config: UsageMonitorConfig): void {
  const storage = readSafeStorage();
  if (!storage) return;
  try {
    storage.setItem(USAGE_CONFIG_STORAGE_KEY, JSON.stringify(config));
  } catch {
    // Ignore storage quota / security errors
  }
}

export function formatLocalDateKey(date: Date = new Date()): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

export function calculateModelCostUsd(
  counts: ModelTokenCounts,
  rate: ModelPricingRate
): number {
  const inputTokens = Math.max(0, Number.isFinite(counts.inputTokens) ? counts.inputTokens : 0);
  const outputTokens = Math.max(
    0,
    Number.isFinite(counts.outputTokens) ? counts.outputTokens : 0
  );
  const inputRate = Math.max(
    0,
    Number.isFinite(rate.inputPerMillionUsd) ? rate.inputPerMillionUsd : 0
  );
  const outputRate = Math.max(
    0,
    Number.isFinite(rate.outputPerMillionUsd) ? rate.outputPerMillionUsd : 0
  );

  return (inputTokens * inputRate + outputTokens * outputRate) / 1_000_000;
}

function createEmptyPeriodAccumulator(): {
  inputTokens: number;
  outputTokens: number;
  usdCost: number;
  requestCount: number;
  byModel: Partial<Record<TrackedModelId, ModelUsageBreakdownItem>>;
} {
  return {
    inputTokens: 0,
    outputTokens: 0,
    usdCost: 0,
    requestCount: 0,
    byModel: {},
  };
}

function addModelCountsToAccumulator(
  acc: {
    inputTokens: number;
    outputTokens: number;
    usdCost: number;
    requestCount: number;
    byModel: Partial<Record<TrackedModelId, ModelUsageBreakdownItem>>;
  },
  byModel: Partial<Record<TrackedModelId, ModelTokenCounts>>,
  requestCount: number,
  pricing: ModelPricingMap
): void {
  acc.requestCount += Math.max(0, requestCount);
  for (const [modelKey, counts] of Object.entries(byModel)) {
    if (!counts || !isTrackedModelId(modelKey)) continue;
    const rate = pricing[modelKey] ?? DEFAULT_MODEL_PRICING[modelKey];
    const inTok = Math.max(0, counts.inputTokens);
    const outTok = Math.max(0, counts.outputTokens);
    const costUsd = calculateModelCostUsd(
      { inputTokens: inTok, outputTokens: outTok },
      rate
    );
    acc.inputTokens += inTok;
    acc.outputTokens += outTok;
    acc.usdCost += costUsd;

    const existing = acc.byModel[modelKey];
    if (existing) {
      existing.inputTokens += inTok;
      existing.outputTokens += outTok;
      existing.totalTokens += inTok + outTok;
      existing.usdCost += costUsd;
    } else {
      acc.byModel[modelKey] = {
        model: modelKey,
        inputTokens: inTok,
        outputTokens: outTok,
        totalTokens: inTok + outTok,
        usdCost: costUsd,
      };
    }
  }
}

function finalizePeriodSummary(acc: {
  inputTokens: number;
  outputTokens: number;
  usdCost: number;
  requestCount: number;
  byModel: Partial<Record<TrackedModelId, ModelUsageBreakdownItem>>;
}): UsagePeriodSummary {
  return {
    inputTokens: acc.inputTokens,
    outputTokens: acc.outputTokens,
    totalTokens: acc.inputTokens + acc.outputTokens,
    usdCost: acc.usdCost,
    requestCount: acc.requestCount,
    byModel: acc.byModel,
  };
}

export function computeUsageSnapshot(
  ledger: UsageLedgerData,
  config: UsageMonitorConfig,
  now: Date = new Date(),
  hasEstimatedLiveTokens = false
): UsageSnapshot {
  const todayKey = formatLocalDateKey(now);
  const monthPrefix = todayKey.slice(0, 7);

  const todayAcc = createEmptyPeriodAccumulator();
  const monthAcc = createEmptyPeriodAccumulator();
  const allAcc = createEmptyPeriodAccumulator();

  for (const [dateKey, bucket] of Object.entries(ledger.daily)) {
    if (!bucket) continue;
    addModelCountsToAccumulator(allAcc, bucket.byModel, bucket.requestCount, config.pricing);
    if (dateKey.startsWith(monthPrefix)) {
      addModelCountsToAccumulator(monthAcc, bucket.byModel, bucket.requestCount, config.pricing);
    }
    if (dateKey === todayKey) {
      addModelCountsToAccumulator(todayAcc, bucket.byModel, bucket.requestCount, config.pricing);
    }
  }

  addModelCountsToAccumulator(
    allAcc,
    ledger.archivedByModel,
    ledger.archivedRequestCount,
    config.pricing
  );

  const today = finalizePeriodSummary(todayAcc);
  const month = finalizePeriodSummary(monthAcc);
  const all = finalizePeriodSummary(allAcc);

  const monthlyBudget = Math.max(
    0,
    Number.isFinite(config.monthlyBudgetUsd) ? config.monthlyBudgetUsd : 0
  );
  const budgetPercent = monthlyBudget > 0 ? (month.usdCost / monthlyBudget) * 100 : 0;

  let budgetStatus: BudgetStatus = 'normal';
  if (monthlyBudget > 0) {
    if (budgetPercent >= 100) {
      budgetStatus = 'exceeded';
    } else if (budgetPercent >= 80) {
      budgetStatus = 'warning';
    }
  }

  return {
    today,
    month,
    all,
    budgetPercent,
    budgetStatus,
    config: cloneConfig(config),
    hasEstimatedLiveTokens,
  };
}

export function formatUsd(amount: number, mode: 'pill' | 'full' = 'full'): string {
  if (!Number.isFinite(amount) || amount <= 0) {
    return '$0.00';
  }
  if (mode === 'pill') {
    if (amount < 0.01) return `$${amount.toFixed(4)}`;
    if (amount < 1) return `$${amount.toFixed(3)}`;
    return `$${amount.toFixed(2)}`;
  }
  if (amount < 1) return `$${amount.toFixed(4)}`;
  return `$${amount.toFixed(2)}`;
}

export function formatTokenCount(count: number, compact = false): string {
  const n = Math.max(0, Math.round(Number.isFinite(count) ? count : 0));
  if (!compact) {
    return n.toLocaleString('en-US');
  }
  if (n < 1000) return `${n}`;
  if (n < 1_000_000) {
    return `${(n / 1000).toFixed(n >= 10_000 ? 0 : 1)}K`;
  }
  return `${(n / 1_000_000).toFixed(2)}M`;
}

function readOptionalFiniteNumber(
  obj: Record<string, unknown>,
  ...keys: string[]
): number | undefined {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === 'number' && Number.isFinite(val) && val >= 0) {
      return val;
    }
  }
  return undefined;
}

export function extractGenerateContentUsage(
  rawUsage: unknown
): { inputTokens: number; outputTokens: number } | null {
  if (!rawUsage || typeof rawUsage !== 'object') return null;
  const obj = rawUsage as Record<string, unknown>;

  const prompt = readOptionalFiniteNumber(obj, 'promptTokenCount', 'prompt_token_count');
  const toolUsePrompt = readOptionalFiniteNumber(
    obj,
    'toolUsePromptTokenCount',
    'tool_use_prompt_token_count'
  );
  const candidates = readOptionalFiniteNumber(
    obj,
    'candidatesTokenCount',
    'candidates_token_count'
  );
  const response = readOptionalFiniteNumber(
    obj,
    'responseTokenCount',
    'response_token_count'
  );
  const thoughts = readOptionalFiniteNumber(
    obj,
    'thoughtsTokenCount',
    'thoughts_token_count'
  );
  const total = readOptionalFiniteNumber(obj, 'totalTokenCount', 'total_token_count');

  const inputTokens = Math.max(0, Math.round((prompt ?? 0) + (toolUsePrompt ?? 0)));

  let outputTokens = 0;
  if (candidates !== undefined || response !== undefined || thoughts !== undefined) {
    outputTokens = Math.max(
      0,
      Math.round((candidates ?? response ?? 0) + (thoughts ?? 0))
    );
  } else if (total !== undefined) {
    outputTokens = Math.max(0, Math.round(total - inputTokens));
  }

  if (inputTokens === 0 && outputTokens === 0) {
    return null;
  }

  return { inputTokens, outputTokens };
}

export class UsageMonitorStore {
  private ledger: UsageLedgerData;
  private config: UsageMonitorConfig;
  private hasEstimatedLiveTokens = false;
  private cachedDateKey: string;
  private cachedSnapshot: UsageSnapshot;
  private readonly listeners = new Set<() => void>();

  constructor() {
    this.ledger = loadLedgerFromStorage();
    this.config = loadConfigFromStorage();
    const now = new Date();
    this.cachedDateKey = formatLocalDateKey(now);
    this.cachedSnapshot = computeUsageSnapshot(
      this.ledger,
      this.config,
      now,
      this.hasEstimatedLiveTokens
    );
  }

  private rebuildSnapshot(now: Date = new Date()): void {
    this.cachedDateKey = formatLocalDateKey(now);
    this.cachedSnapshot = computeUsageSnapshot(
      this.ledger,
      this.config,
      now,
      this.hasEstimatedLiveTokens
    );
  }

  private notifyListeners(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  private pruneOldDaysIfNeeded(currentMonthPrefix: string): void {
    const keys = Object.keys(this.ledger.daily).sort();
    if (keys.length <= MAX_DAILY_BUCKETS) return;

    let excess = keys.length - MAX_DAILY_BUCKETS;
    for (const key of keys) {
      if (excess <= 0) break;
      if (key.startsWith(currentMonthPrefix)) continue;

      const bucket = this.ledger.daily[key];
      if (bucket) {
        this.ledger.archivedRequestCount += Math.max(0, bucket.requestCount);
        for (const [modelKey, counts] of Object.entries(bucket.byModel)) {
          if (!counts || !isTrackedModelId(modelKey)) continue;
          const prev = this.ledger.archivedByModel[modelKey] ?? {
            inputTokens: 0,
            outputTokens: 0,
          };
          this.ledger.archivedByModel[modelKey] = {
            inputTokens: prev.inputTokens + Math.max(0, counts.inputTokens),
            outputTokens: prev.outputTokens + Math.max(0, counts.outputTokens),
          };
        }
      }

      delete this.ledger.daily[key];
      excess--;
    }
  }

  getSnapshot(now?: Date): UsageSnapshot {
    if (now) {
      return computeUsageSnapshot(
        this.ledger,
        this.config,
        now,
        this.hasEstimatedLiveTokens
      );
    }
    const currentDateKey = formatLocalDateKey(new Date());
    if (currentDateKey !== this.cachedDateKey) {
      this.rebuildSnapshot(new Date());
    }
    return this.cachedSnapshot;
  }

  recordUsage(delta: ApiTokenUsageDelta, now: Date = new Date()): void {
    const inputTokens = sanitizeNonNegInt(delta.inputTokens);
    const outputTokens = sanitizeNonNegInt(delta.outputTokens);
    const requestDelta = sanitizeNonNegInt(delta.requestDelta ?? 0);

    if (inputTokens === 0 && outputTokens === 0 && requestDelta === 0) {
      return;
    }

    const dateKey = formatLocalDateKey(now);
    const monthPrefix = dateKey.slice(0, 7);
    const existing = this.ledger.daily[dateKey] ?? {
      byModel: {},
      requestCount: 0,
    };

    const prevModelCounts = existing.byModel[delta.model] ?? {
      inputTokens: 0,
      outputTokens: 0,
    };

    existing.byModel[delta.model] = {
      inputTokens: prevModelCounts.inputTokens + inputTokens,
      outputTokens: prevModelCounts.outputTokens + outputTokens,
    };
    existing.requestCount += requestDelta;

    this.ledger.daily[dateKey] = existing;
    this.ledger.updatedAt = now.getTime();
    this.pruneOldDaysIfNeeded(monthPrefix);

    if (delta.isEstimated) {
      this.hasEstimatedLiveTokens = true;
    }

    saveLedgerToStorage(this.ledger);
    this.rebuildSnapshot(now);
    this.notifyListeners();
  }

  updateMonthlyBudget(usd: number): void {
    if (typeof usd !== 'number' || !Number.isFinite(usd)) return;
    const sanitized = Math.max(0, Math.round(usd * 10000) / 10000);
    this.config.monthlyBudgetUsd = sanitized;
    saveConfigToStorage(this.config);
    this.rebuildSnapshot(new Date());
    this.notifyListeners();
  }

  updateModelPricing(model: TrackedModelId, partial: Partial<ModelPricingRate>): void {
    const current = this.config.pricing[model] ?? DEFAULT_MODEL_PRICING[model];
    const nextInput =
      partial.inputPerMillionUsd !== undefined &&
      Number.isFinite(partial.inputPerMillionUsd) &&
      partial.inputPerMillionUsd >= 0
        ? partial.inputPerMillionUsd
        : current.inputPerMillionUsd;
    const nextOutput =
      partial.outputPerMillionUsd !== undefined &&
      Number.isFinite(partial.outputPerMillionUsd) &&
      partial.outputPerMillionUsd >= 0
        ? partial.outputPerMillionUsd
        : current.outputPerMillionUsd;

    this.config.pricing[model] = {
      inputPerMillionUsd: nextInput,
      outputPerMillionUsd: nextOutput,
    };
    saveConfigToStorage(this.config);
    this.rebuildSnapshot(new Date());
    this.notifyListeners();
  }

  resetPricingToDefaults(): void {
    this.config.pricing = cloneDefaultPricing();
    saveConfigToStorage(this.config);
    this.rebuildSnapshot(new Date());
    this.notifyListeners();
  }

  resetUsageLedger(): void {
    this.ledger = createEmptyLedger();
    this.hasEstimatedLiveTokens = false;
    saveLedgerToStorage(this.ledger);
    this.rebuildSnapshot(new Date());
    this.notifyListeners();
  }

  refreshDateBoundary(now: Date = new Date()): void {
    const nextDateKey = formatLocalDateKey(now);
    if (nextDateKey !== this.cachedDateKey) {
      this.rebuildSnapshot(now);
      this.notifyListeners();
    }
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  reloadFromStorage(): void {
    this.ledger = loadLedgerFromStorage();
    this.config = loadConfigFromStorage();
    this.hasEstimatedLiveTokens = false;
    this.rebuildSnapshot(new Date());
    this.notifyListeners();
  }
}

export const usageMonitor = new UsageMonitorStore();
