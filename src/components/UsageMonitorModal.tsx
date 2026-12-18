import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Coins,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { getGeminiModelDefaultPricing } from '../config/geminiConfig';
import {
  DEFAULT_MODEL_PRICING,
  TRACKED_MODEL_META,
  formatTokenCount,
  formatUsd,
  getTrackedModelLabel,
} from '../services/usageMonitor';
import type {
  ModelPricingMap,
  ModelPricingRate,
  ActiveTrackedModelId,
  UsagePeriodKey,
  UsageSnapshot,
} from '../types/usage';

interface UsageMonitorModalProps {
  isOpen: boolean;
  snapshot: UsageSnapshot;
  isRecordingActive: boolean;
  onClose: () => void;
  onUpdateMonthlyBudget: (usd: number) => void;
  onUpdateModelPricing: (
    model: ActiveTrackedModelId,
    partial: Partial<ModelPricingRate>
  ) => void;
  onResetPricing: () => void;
  onResetUsage: () => void;
}

type PricingDrafts = Record<string, { input: string; output: string }>;

const PERIOD_ITEMS: ReadonlyArray<{
  key: UsagePeriodKey;
  label: string;
  heroLabel: string;
}> = [
  { key: 'today', label: '今日', heroLabel: '今日累積費用' },
  { key: 'month', label: '本月', heroLabel: '本月累積費用' },
  { key: 'all', label: '累計', heroLabel: '歷史累計費用' },
];

function buildPricingDrafts(pricing: ModelPricingMap): PricingDrafts {
  const drafts: PricingDrafts = {};
  for (const meta of TRACKED_MODEL_META) {
    const rate =
      pricing[meta.id] ??
      DEFAULT_MODEL_PRICING[meta.id] ??
      getGeminiModelDefaultPricing(meta.id);
    drafts[meta.id] = {
      input: String(rate.inputPerMillionUsd),
      output: String(rate.outputPerMillionUsd),
    };
  }
  return drafts;
}

export const UsageMonitorModal: React.FC<UsageMonitorModalProps> = (props) => {
  if (!props.isOpen) return null;
  return <UsageMonitorModalContent {...props} />;
};

const UsageMonitorModalContent: React.FC<UsageMonitorModalProps> = ({
  snapshot,
  isRecordingActive,
  onClose,
  onUpdateMonthlyBudget,
  onUpdateModelPricing,
  onResetPricing,
  onResetUsage,
}) => {
  const [selectedPeriod, setSelectedPeriod] = useState<UsagePeriodKey>('month');
  const [isPricingOpen, setIsPricingOpen] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);
  const [budgetDraft, setBudgetDraft] = useState<string>(() =>
    String(snapshot.config.monthlyBudgetUsd)
  );
  const [pricingDrafts, setPricingDrafts] = useState<PricingDrafts>(() =>
    buildPricingDrafts(snapshot.config.pricing)
  );

  const activePeriodMeta =
    PERIOD_ITEMS.find((p) => p.key === selectedPeriod) ?? PERIOD_ITEMS[1];
  const activeSummary = snapshot[selectedPeriod];
  const breakdownItems = Object.values(activeSummary.byModel)
    .filter((item): item is NonNullable<typeof item> =>
      Boolean(item && item.totalTokens > 0)
    )
    .sort((a, b) => b.usdCost - a.usdCost);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  const handleBudgetChange = (raw: string) => {
    setBudgetDraft(raw);
    const trimmed = raw.trim();
    if (!trimmed) return;
    const parsed = Number(trimmed);
    if (Number.isFinite(parsed) && parsed >= 0) {
      onUpdateMonthlyBudget(parsed);
    }
  };

  const handleBudgetBlur = () => {
    const trimmed = budgetDraft.trim();
    const parsed = Number(trimmed);
    if (!trimmed || !Number.isFinite(parsed) || parsed < 0) {
      setBudgetDraft(String(snapshot.config.monthlyBudgetUsd));
    } else {
      setBudgetDraft(String(parsed));
    }
  };

  const handlePricingChange = (
    model: ActiveTrackedModelId,
    field: 'input' | 'output',
    raw: string
  ) => {
    setPricingDrafts((prev) => ({
      ...prev,
      [model]: {
        ...prev[model],
        [field]: raw,
      },
    }));

    const trimmed = raw.trim();
    if (!trimmed) return;
    const parsed = Number(trimmed);
    if (Number.isFinite(parsed) && parsed >= 0) {
      onUpdateModelPricing(
        model,
        field === 'input'
          ? { inputPerMillionUsd: parsed }
          : { outputPerMillionUsd: parsed }
      );
    }
  };

  const handlePricingBlur = (model: ActiveTrackedModelId, field: 'input' | 'output') => {
    const raw = (pricingDrafts[model]?.[field] ?? '').trim();
    const parsed = Number(raw);
    const currentRate =
      snapshot.config.pricing[model] ??
      DEFAULT_MODEL_PRICING[model] ??
      getGeminiModelDefaultPricing(model);
    const fallbackVal =
      field === 'input'
        ? currentRate.inputPerMillionUsd
        : currentRate.outputPerMillionUsd;

    if (!raw || !Number.isFinite(parsed) || parsed < 0) {
      setPricingDrafts((prev) => ({
        ...prev,
        [model]: {
          ...(prev[model] ?? {
            input: String(currentRate.inputPerMillionUsd),
            output: String(currentRate.outputPerMillionUsd),
          }),
          [field]: String(fallbackVal),
        },
      }));
    }
  };

  const handleRestoreDefaultPricing = () => {
    onResetPricing();
    setPricingDrafts(buildPricingDrafts(DEFAULT_MODEL_PRICING));
  };

  const hasBudgetCap = snapshot.config.monthlyBudgetUsd > 0;
  const budgetStatusLabel = !hasBudgetCap
    ? '未設上限'
    : snapshot.budgetStatus === 'exceeded'
    ? '已超出預算'
    : snapshot.budgetStatus === 'warning'
    ? '即將達上限'
    : '正常';

  const barWidthPct = Math.min(100, Math.max(0, snapshot.budgetPercent));

  return (
    <div
      className="backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="API 用量監測"
    >
      <div className="sheet-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Coins size={18} style={{ color: 'var(--signal-fast)' }} />
            <h2 className="modal-title">API 用量監測</h2>
            {isRecordingActive && (
              <span className="telemetry-chip is-fast">
                <span className="usage-live-dot" />
                即時監測中
              </span>
            )}
          </div>
          <button
            id="btn-close-usage-monitor"
            type="button"
            className="icon-btn"
            style={{ height: '34px', minWidth: '34px', padding: 0 }}
            onClick={onClose}
            aria-label="關閉用量監測"
          >
            <X size={16} />
          </button>
        </div>

        <div className="usage-period-grid" role="tablist" aria-label="統計區間">
          {PERIOD_ITEMS.map((item) => {
            const periodSummary = snapshot[item.key];
            const isActive = selectedPeriod === item.key;
            return (
              <button
                key={item.key}
                id={`btn-usage-period-${item.key}`}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`usage-period-card ${isActive ? 'is-active' : ''}`}
                onClick={() => setSelectedPeriod(item.key)}
              >
                <span className="usage-period-label">{item.label}</span>
                <span className="usage-period-usd">
                  {formatUsd(periodSummary.usdCost, 'full')}
                </span>
                <span className="usage-period-tokens">
                  {formatTokenCount(periodSummary.totalTokens, true)} tok
                </span>
              </button>
            );
          })}
        </div>

        <div className="usage-hero-card">
          <div className="usage-hero-header">
            <span className="usage-hero-title">{activePeriodMeta.heroLabel}</span>
            <span className="usage-hero-req">
              {formatTokenCount(activeSummary.requestCount)} 次呼叫
            </span>
          </div>

          <div className="usage-hero-amount">
            <span className="usage-hero-usd" id="usage-hero-usd">
              {formatUsd(activeSummary.usdCost, 'full')}
            </span>
            <span className="usage-hero-currency">USD</span>
          </div>

          <div className="usage-token-grid">
            <div className="usage-token-cell">
              <span className="usage-token-label">輸入 Input</span>
              <span className="usage-token-value" id="usage-detail-input">
                {formatTokenCount(activeSummary.inputTokens)}
              </span>
            </div>
            <div className="usage-token-cell">
              <span className="usage-token-label">輸出 Output (含思考)</span>
              <span className="usage-token-value" id="usage-detail-output">
                {formatTokenCount(activeSummary.outputTokens)}
              </span>
            </div>
            <div className="usage-token-cell">
              <span className="usage-token-label">總計 Tokens</span>
              <span className="usage-token-value" id="usage-detail-total">
                {formatTokenCount(activeSummary.totalTokens)}
              </span>
            </div>
          </div>

          {breakdownItems.length > 0 && (
            <div className="usage-breakdown-block" id="usage-model-breakdown">
              <div className="usage-breakdown-header">各模型費用明細</div>
              <div className="usage-breakdown-list">
                {breakdownItems.map((item) => {
                  const sharePercent =
                    activeSummary.usdCost > 0
                      ? Math.min(
                          100,
                          Math.round((item.usdCost / activeSummary.usdCost) * 100)
                        )
                      : 0;
                  return (
                    <div key={item.model} className="usage-breakdown-row">
                      <div className="usage-breakdown-top">
                        <span className="usage-breakdown-name">
                          {getTrackedModelLabel(item.model)}
                        </span>
                        <span className="usage-breakdown-cost">
                          {formatUsd(item.usdCost)}
                        </span>
                      </div>
                      <div className="usage-breakdown-sub">
                        <span>
                          輸入 {formatTokenCount(item.inputTokens)} · 輸出{' '}
                          {formatTokenCount(item.outputTokens)}
                        </span>
                        <span>{sharePercent}%</span>
                      </div>
                      <div className="usage-breakdown-bar-track" aria-hidden="true">
                        <div
                          className="usage-breakdown-bar-fill"
                          style={{ width: `${sharePercent}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {snapshot.hasEstimatedLiveTokens && (
            <p className="field-hint" style={{ marginTop: '0.25rem' }}>
              註：極速語音串流若尚未回傳官方計量，將以實送音訊估算並於回傳時自動對齊。
            </p>
          )}
        </div>

        <div className="budget-card">
          <div className="budget-top-row">
            <div className="budget-title-group">
              <span className="budget-title">每月預算進度</span>
              <span className={`budget-status-badge is-${snapshot.budgetStatus}`}>
                {snapshot.budgetStatus !== 'normal' && hasBudgetCap && (
                  <AlertTriangle size={11} />
                )}
                {budgetStatusLabel}
              </span>
            </div>

            <label className="budget-input-wrap" htmlFor="input-monthly-budget">
              <span className="budget-input-prefix">$</span>
              <input
                id="input-monthly-budget"
                type="number"
                inputMode="decimal"
                min="0"
                step="0.5"
                className="budget-input"
                value={budgetDraft}
                onChange={(e) => handleBudgetChange(e.target.value)}
                onBlur={handleBudgetBlur}
                aria-label="每月預算上限（美元）"
              />
            </label>
          </div>

          <div className="budget-bar-track" aria-hidden="true">
            <div
              className={`budget-bar-fill is-${snapshot.budgetStatus}`}
              style={{ width: `${hasBudgetCap ? barWidthPct : 0}%` }}
            />
          </div>

          <div className="budget-caption-row">
            {hasBudgetCap ? (
              <span className="budget-caption" id="usage-budget-caption">
                {formatUsd(snapshot.month.usdCost, 'full')} / $
                {snapshot.config.monthlyBudgetUsd.toFixed(2)} USD（
                {snapshot.budgetPercent.toFixed(1)}%）
              </span>
            ) : (
              <span className="budget-caption" id="usage-budget-caption">
                未設定預算上限（填寫大於 0 的金額即可啟用提醒）
              </span>
            )}
          </div>

          {hasBudgetCap && snapshot.budgetStatus === 'exceeded' && (
            <p className="budget-alert-text is-exceeded">
              已達本月預算上限（僅提醒，不中斷錄音）
            </p>
          )}
          {hasBudgetCap && snapshot.budgetStatus === 'warning' && (
            <p className="budget-alert-text is-warning">
              本月用量已達預算 80% 以上，請留意額度使用
            </p>
          )}
        </div>

        <div className="pricing-accordion">
          <button
            id="btn-toggle-pricing-editor"
            type="button"
            className="pricing-toggle-btn"
            aria-expanded={isPricingOpen}
            onClick={() => setIsPricingOpen((prev) => !prev)}
          >
            <div className="pricing-toggle-copy">
              <span className="pricing-toggle-title">自訂模型美元單價</span>
              <span className="pricing-toggle-sub">
                修改後即時重算今日 / 本月 / 累計歷史費用
              </span>
            </div>
            {isPricingOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>

          {isPricingOpen && (
            <div className="pricing-body">
              {TRACKED_MODEL_META.map((meta) => {
                const fallbackRate =
                  snapshot.config.pricing[meta.id] ??
                  DEFAULT_MODEL_PRICING[meta.id] ??
                  getGeminiModelDefaultPricing(meta.id);
                const draft = pricingDrafts[meta.id] ?? {
                  input: String(fallbackRate.inputPerMillionUsd),
                  output: String(fallbackRate.outputPerMillionUsd),
                };
                return (
                  <div key={meta.id} className="pricing-row">
                    <div className="pricing-model-head">
                      <span className="pricing-model-name">{meta.label}</span>
                      <span className="pricing-model-hint">{meta.roleHint}</span>
                    </div>
                    <div className="pricing-input-grid">
                      <label
                        className="pricing-field"
                        htmlFor={`input-price-${meta.id}-in`}
                      >
                        <span className="pricing-field-label">輸入 $/1M</span>
                        <input
                          id={`input-price-${meta.id}-in`}
                          type="number"
                          inputMode="decimal"
                          min="0"
                          step="0.05"
                          className="pricing-num-input"
                          value={draft.input}
                          onChange={(e) =>
                            handlePricingChange(meta.id, 'input', e.target.value)
                          }
                          onBlur={() => handlePricingBlur(meta.id, 'input')}
                        />
                      </label>

                      <label
                        className="pricing-field"
                        htmlFor={`input-price-${meta.id}-out`}
                      >
                        <span className="pricing-field-label">輸出 $/1M</span>
                        <input
                          id={`input-price-${meta.id}-out`}
                          type="number"
                          inputMode="decimal"
                          min="0"
                          step="0.05"
                          className="pricing-num-input"
                          value={draft.output}
                          onChange={(e) =>
                            handlePricingChange(meta.id, 'output', e.target.value)
                          }
                          onBlur={() => handlePricingBlur(meta.id, 'output')}
                        />
                      </label>
                    </div>
                  </div>
                );
              })}

              <button
                id="btn-reset-pricing"
                type="button"
                className="icon-btn"
                style={{ width: '100%', height: '36px', fontSize: '0.8rem' }}
                onClick={handleRestoreDefaultPricing}
              >
                <RotateCcw size={13} />
                還原官方預設
              </button>
            </div>
          )}
        </div>

        <div className="usage-footer-row">
          <span className="field-hint" style={{ flex: 1 }}>
            估算僅供參考，實際帳單以 Google AI Studio 為準
          </span>

          {!confirmReset ? (
            <button
              id="btn-reset-usage"
              type="button"
              className="icon-btn"
              style={{
                height: '34px',
                fontSize: '0.78rem',
                color: 'var(--signal-rec)',
              }}
              onClick={() => setConfirmReset(true)}
            >
              <Trash2 size={13} />
              重設用量
            </button>
          ) : (
            <div style={{ display: 'flex', gap: '0.35rem', flexShrink: 0 }}>
              <button
                id="btn-cancel-reset-usage"
                type="button"
                className="icon-btn"
                style={{ height: '34px', fontSize: '0.76rem' }}
                onClick={() => setConfirmReset(false)}
              >
                取消
              </button>
              <button
                id="btn-confirm-reset-usage"
                type="button"
                className="icon-btn"
                style={{
                  height: '34px',
                  fontSize: '0.76rem',
                  backgroundColor: 'var(--signal-rec-soft)',
                  borderColor: 'var(--signal-rec)',
                  color: 'var(--signal-rec)',
                }}
                onClick={() => {
                  onResetUsage();
                  setConfirmReset(false);
                }}
              >
                確認歸零
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
