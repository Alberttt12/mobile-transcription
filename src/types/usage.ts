export type DefaultActiveModelId =
  | 'gemini-transcribe-live-1'
  | 'gemini-transcribe-1'
  | 'gemini-3.5-flash-lite'
  | 'gemini-helium';

export type ActiveTrackedModelId = DefaultActiveModelId | (string & {});

/** Retired models kept so historical ledgers retain their original cost and labels. */
export type LegacyTrackedModelId =
  | 'gemini-3.5-transcribe-live'
  | 'gemini-4-hydrogen';

export type TrackedModelId = ActiveTrackedModelId | LegacyTrackedModelId;

export type UsagePeriodKey = 'today' | 'month' | 'all';

export type BudgetStatus = 'normal' | 'warning' | 'exceeded';

export interface ModelTokenCounts {
  inputTokens: number;
  outputTokens: number;
}

export interface ModelPricingRate {
  inputPerMillionUsd: number;
  outputPerMillionUsd: number;
}

export type ModelPricingMap = Record<string, ModelPricingRate>;

export interface UsageDayBucket {
  byModel: Partial<Record<TrackedModelId, ModelTokenCounts>>;
  requestCount: number;
}

export interface UsageLedgerData {
  version: 1;
  daily: Record<string, UsageDayBucket>;
  archivedByModel: Partial<Record<TrackedModelId, ModelTokenCounts>>;
  archivedRequestCount: number;
  updatedAt: number;
}

export interface UsageMonitorConfig {
  monthlyBudgetUsd: number;
  pricing: ModelPricingMap;
}

export interface ModelUsageBreakdownItem {
  model: TrackedModelId;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  usdCost: number;
}

export interface UsagePeriodSummary {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  usdCost: number;
  requestCount: number;
  byModel: Partial<Record<TrackedModelId, ModelUsageBreakdownItem>>;
}

export interface UsageSnapshot {
  today: UsagePeriodSummary;
  month: UsagePeriodSummary;
  all: UsagePeriodSummary;
  budgetPercent: number;
  budgetStatus: BudgetStatus;
  config: UsageMonitorConfig;
  hasEstimatedLiveTokens: boolean;
}

export interface ApiTokenUsageDelta {
  model: TrackedModelId;
  inputTokens: number;
  outputTokens: number;
  requestDelta?: number;
  isEstimated?: boolean;
}
