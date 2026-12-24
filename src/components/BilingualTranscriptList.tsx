import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowDown, Copy, RefreshCw, Search, X } from 'lucide-react';
import { FAST_TEXT_MODEL, getGeminiModelDisplayName } from '../config/geminiConfig';
import type {
  RecorderPhase,
  TargetLanguage,
  TranscriptionMode,
  TranscriptSegment,
  TranscriptViewMode,
} from '../types/recording';

interface BilingualTranscriptListProps {
  segments: TranscriptSegment[];
  interimText: string;
  phase: RecorderPhase;
  targetLanguage: TargetLanguage;
  transcriptionMode: TranscriptionMode;
  vadEnabled: boolean;
  isVadSpeaking: boolean;
  pendingEcoUtterances: number;
  viewMode: TranscriptViewMode;
  onChangeViewMode: (mode: TranscriptViewMode) => void;
  onRetryTranslation: (segmentId: string) => void;
  onRetryAllFailed?: () => void;
  onCopyTranscript: () => void;
}

const AUTO_SCROLL_BOTTOM_THRESHOLD_PX = 96;

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function highlightSearchMatches(text: string, query: string): React.ReactNode {
  const trimmed = query.trim();
  if (!trimmed) return text;
  const regex = new RegExp(`(${escapeRegExp(trimmed)})`, 'gi');
  const parts = text.split(regex);
  if (parts.length <= 1) return text;
  const lowerQuery = trimmed.toLowerCase();
  return parts.map((part, idx) =>
    part.toLowerCase() === lowerQuery ? (
      <mark key={idx} className="search-highlight">
        {part}
      </mark>
    ) : (
      part
    )
  );
}

interface TranscriptSegmentCardProps {
  seg: TranscriptSegment;
  viewMode: TranscriptViewMode;
  targetLanguage: TargetLanguage;
  isCompleted: boolean;
  searchQuery: string;
  onRetryTranslation: (segmentId: string) => void;
}

const TranscriptSegmentCard = React.memo<TranscriptSegmentCardProps>(
  ({ seg, viewMode, targetLanguage, isCompleted, searchQuery, onRetryTranslation }) => (
    <article className="segment-card">
      <div className="segment-meta">
        <span>[{seg.formattedTime}]</span>
        {seg.detectedLanguage && <span>{seg.detectedLanguage}</span>}
      </div>

      {seg.audioRetryPending ? (
        <span className="translation-pending" style={{ flexWrap: 'wrap' }}>
          此段語音轉錄失敗
          <button
            type="button"
            onClick={() => onRetryTranslation(seg.id)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '3px',
              color: 'var(--signal-fast)',
              fontSize: '0.78rem',
            }}
          >
            <RefreshCw size={12} />
            重新轉錄
          </button>
        </span>
      ) : (
        <>
          {viewMode !== 'translation' && (
            <p className="segment-verbatim">
              {highlightSearchMatches(seg.verbatimText, searchQuery)}
            </p>
          )}

          {viewMode !== 'verbatim' && (
            <div
              className={`segment-translation ${
                viewMode === 'translation' ? 'is-only' : ''
              }`}
            >
              {seg.translationStatus === 'done' && seg.translatedText ? (
                highlightSearchMatches(seg.translatedText, searchQuery)
              ) : seg.translationStatus === 'retrying' ? (
                <span
                  className="translation-pending"
                  style={{ color: 'var(--signal-amber)', flexWrap: 'wrap' }}
                >
                  <RefreshCw size={12} />
                  <span>
                    {seg.retryInfo || 'API 速率保護，自動排程重試中⋯'}
                  </span>
                </span>
              ) : seg.translationStatus === 'error' ||
                (seg.translationStatus === 'done' && !seg.translatedText) ? (
                <span className="translation-pending" style={{ flexWrap: 'wrap' }}>
                  <span title={seg.translationError}>
                    翻譯失敗
                    {seg.translationError ? `（${seg.translationError}）` : ''}
                  </span>
                  <button
                    type="button"
                    onClick={() => onRetryTranslation(seg.id)}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '3px',
                      color: 'var(--signal-fast)',
                      fontSize: '0.78rem',
                    }}
                  >
                    <RefreshCw size={12} />
                    重試
                  </button>
                </span>
              ) : (
                <span className="translation-pending">
                  同步翻譯為{targetLanguage}中⋯
                  {isCompleted && (
                    <button
                      type="button"
                      onClick={() => onRetryTranslation(seg.id)}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '3px',
                        color: 'var(--signal-fast)',
                        fontSize: '0.78rem',
                      }}
                    >
                      <RefreshCw size={12} />
                      重試
                    </button>
                  )}
                </span>
              )}
            </div>
          )}
        </>
      )}
    </article>
  )
);

export const BilingualTranscriptList: React.FC<BilingualTranscriptListProps> = React.memo(({
  segments,
  interimText,
  phase,
  targetLanguage,
  transcriptionMode,
  vadEnabled,
  isVadSpeaking,
  pendingEcoUtterances,
  viewMode,
  onChangeViewMode,
  onRetryTranslation,
  onRetryAllFailed,
  onCopyTranscript,
}) => {
  const sectionRef = useRef<HTMLElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const isNearBottomRef = useRef(true);
  const [showScrollToLatest, setShowScrollToLatest] = useState(false);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const isLive =
    phase === 'CONNECTING' || phase === 'RECORDING' || phase === 'PAUSED';
  const failedCount = useMemo(
    () => segments.filter((s) => s.translationStatus === 'error').length,
    [segments]
  );

  const normalizedQuery = isSearchOpen ? searchQuery.trim().toLowerCase() : '';
  const displayedSegments = useMemo(() => {
    if (!normalizedQuery) return segments;
    return segments.filter(
      (s) =>
        s.verbatimText.toLowerCase().includes(normalizedQuery) ||
        s.translatedText.toLowerCase().includes(normalizedQuery)
    );
  }, [segments, normalizedQuery]);

  useEffect(() => {
    const scroller = sectionRef.current?.closest('.workspace-body');
    if (!scroller) return;

    const handleScroll = () => {
      const distanceFromBottom =
        scroller.scrollHeight - (scroller.scrollTop + scroller.clientHeight);
      const nearBottom = distanceFromBottom <= AUTO_SCROLL_BOTTOM_THRESHOLD_PX;
      isNearBottomRef.current = nearBottom;
      setShowScrollToLatest(!nearBottom);
    };

    scroller.addEventListener('scroll', handleScroll, { passive: true });
    return () => {
      scroller.removeEventListener('scroll', handleScroll);
    };
  }, []);

  useEffect(() => {
    if (
      isLive &&
      !isSearchOpen &&
      isNearBottomRef.current &&
      bottomRef.current
    ) {
      bottomRef.current.scrollIntoView({ behavior: 'auto', block: 'nearest' });
    }
  }, [segments.length, interimText, isLive, isSearchOpen, pendingEcoUtterances]);

  const handleScrollToLatest = () => {
    isNearBottomRef.current = true;
    setShowScrollToLatest(false);
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };

  const renderLiveStatusCard = () => {
    if (phase === 'PAUSED') {
      return (
        <span style={{ color: 'var(--signal-amber)', fontSize: '0.86rem' }}>
          錄音已暫停，點擊下方「繼續錄音」即可接續轉錄，或按「結束並總結」產出摘要。
        </span>
      );
    }

    if (transcriptionMode === 'eco') {
      if (isVadSpeaking) {
        return (
          <span style={{ color: 'var(--ink-primary)', fontSize: '0.88rem' }}>
            偵測到人聲收音中，停頓即整句輸出原文與{targetLanguage}⋯
            <span className="live-cursor is-eco" />
          </span>
        );
      }
      if (pendingEcoUtterances > 0) {
        return (
          <span style={{ color: 'var(--signal-fast)', fontSize: '0.86rem' }}>
            ⚡ {getGeminiModelDisplayName(FAST_TEXT_MODEL)} 正在單次合併轉錄與翻譯語句（{pendingEcoUtterances} 段處理中）⋯
          </span>
        );
      }
      return (
        <span style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>
          🌱 超省額度待命中（靜音期間 0 Token 消耗，開口即自動收音斷句）⋯
        </span>
      );
    }

    if (interimText) {
      return (
        <>
          <span>{interimText}</span>
          <span className="live-cursor" />
        </>
      );
    }

    if (phase === 'CONNECTING') {
      return (
        <span style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>
          音訊預緩衝已啟動，可直接開始說話⋯
        </span>
      );
    }

    if (vadEnabled && !isVadSpeaking) {
      return (
        <span style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>
          🛡️ VAD 靜音省流待命中（已暫停靜音封包，開口即 600ms 預緩衝無縫續傳）⋯
        </span>
      );
    }

    return (
      <span style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>
        正在聆聽語音，邊講邊轉逐字稿與翻譯⋯
      </span>
    );
  };

  return (
    <section
      ref={sectionRef}
      aria-label="即時雙語逐字稿"
      style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}
    >
      <div className="list-toolbar">
        <div className="filter-group" role="tablist" aria-label="逐字稿顯示模式">
          <button
            id="btn-view-bilingual"
            type="button"
            role="tab"
            aria-selected={viewMode === 'bilingual'}
            className={`filter-chip ${viewMode === 'bilingual' ? 'is-active' : ''}`}
            onClick={() => onChangeViewMode('bilingual')}
          >
            雙語對照
          </button>
          <button
            id="btn-view-translation"
            type="button"
            role="tab"
            aria-selected={viewMode === 'translation'}
            className={`filter-chip ${viewMode === 'translation' ? 'is-active' : ''}`}
            onClick={() => onChangeViewMode('translation')}
          >
            僅看{targetLanguage}
          </button>
          <button
            id="btn-view-verbatim"
            type="button"
            role="tab"
            aria-selected={viewMode === 'verbatim'}
            className={`filter-chip ${viewMode === 'verbatim' ? 'is-active' : ''}`}
            onClick={() => onChangeViewMode('verbatim')}
          >
            僅看原文
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          {failedCount > 0 && !isLive && onRetryAllFailed && (
            <button
              id="btn-retry-all-failed"
              type="button"
              className="icon-btn"
              style={{
                height: '32px',
                fontSize: '0.76rem',
                color: 'var(--signal-amber)',
                borderColor: 'hsla(38, 92%, 56%, 0.35)',
              }}
              onClick={onRetryAllFailed}
            >
              <RefreshCw size={12} />
              重試失敗 ({failedCount})
            </button>
          )}

          {segments.length > 0 && (
            <button
              id="btn-toggle-transcript-search"
              type="button"
              className="icon-btn"
              style={{
                height: '32px',
                minWidth: '32px',
                padding: '0 0.5rem',
                fontSize: '0.76rem',
                color: isSearchOpen ? 'var(--signal-fast)' : undefined,
                borderColor: isSearchOpen ? 'hsla(158, 74%, 46%, 0.4)' : undefined,
              }}
              onClick={() => {
                setIsSearchOpen((prev) => {
                  if (prev) setSearchQuery('');
                  return !prev;
                });
              }}
              aria-label="搜尋本篇逐字稿"
              title="搜尋本篇逐字稿"
            >
              <Search size={13} />
            </button>
          )}

          {segments.length > 0 && (
            <button
              id="btn-copy-transcript"
              type="button"
              className="icon-btn"
              style={{ height: '32px', fontSize: '0.76rem' }}
              onClick={onCopyTranscript}
            >
              <Copy size={13} />
              複製逐字稿
            </button>
          )}
        </div>
      </div>

      {isSearchOpen && segments.length > 0 && (
        <div className="transcript-search-row">
          <Search size={14} style={{ color: 'var(--ink-muted)', flexShrink: 0 }} />
          <input
            id="input-transcript-search"
            type="search"
            className="qa-input"
            placeholder="搜尋本篇原文或譯文關鍵字⋯"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            autoFocus
          />
          {normalizedQuery && (
            <span className="search-match-count">
              符合 {displayedSegments.length} / {segments.length} 段
            </span>
          )}
          <button
            type="button"
            className="icon-btn"
            style={{ height: '28px', minWidth: '28px', padding: 0 }}
            onClick={() => {
              setSearchQuery('');
              setIsSearchOpen(false);
            }}
            aria-label="關閉搜尋"
          >
            <X size={13} />
          </button>
        </div>
      )}

      <div className="transcript-stream">
        {normalizedQuery && displayedSegments.length === 0 ? (
          <p style={{ color: 'var(--ink-muted)', fontSize: '0.86rem', textAlign: 'center', padding: '1.25rem 0' }}>
            找不到符合「{searchQuery.trim()}」的段落。
          </p>
        ) : (
          displayedSegments.map((seg) => (
            <TranscriptSegmentCard
              key={seg.id}
              seg={seg}
              viewMode={viewMode}
              targetLanguage={targetLanguage}
              isCompleted={phase === 'COMPLETED'}
              searchQuery={isSearchOpen ? searchQuery : ''}
              onRetryTranslation={onRetryTranslation}
            />
          ))
        )}

        {isLive && (
          <div className="interim-card" aria-live="polite">
            <div style={{ flex: 1 }}>{renderLiveStatusCard()}</div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {isLive && showScrollToLatest && (
        <button
          id="btn-scroll-to-latest"
          type="button"
          className="scroll-to-latest-btn"
          onClick={handleScrollToLatest}
        >
          <ArrowDown size={14} />
          回到最新
        </button>
      )}
    </section>
  );
});
