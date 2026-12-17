import React, { useEffect, useRef } from 'react';
import { Copy, RefreshCw } from 'lucide-react';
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

export const BilingualTranscriptList: React.FC<BilingualTranscriptListProps> = ({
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
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const isLive = phase === 'CONNECTING' || phase === 'RECORDING';
  const failedCount = segments.filter((s) => s.translationStatus === 'error').length;

  useEffect(() => {
    if (isLive && bottomRef.current) {
      bottomRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [segments.length, interimText, isLive, pendingEcoUtterances]);

  const renderLiveStatusCard = () => {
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
            ⚡ Flash-Lite 正在單次合併轉錄與翻譯語句（{pendingEcoUtterances} 段處理中）⋯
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
      aria-label="即時雙語逐字稿"
      style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}
    >
      <div className="list-toolbar">
        <div className="filter-group" role="tablist" aria-label="逐字稿顯示模式">
          <button
            id="btn-view-bilingual"
            type="button"
            className={`filter-chip ${viewMode === 'bilingual' ? 'is-active' : ''}`}
            onClick={() => onChangeViewMode('bilingual')}
          >
            雙語對照
          </button>
          <button
            id="btn-view-translation"
            type="button"
            className={`filter-chip ${viewMode === 'translation' ? 'is-active' : ''}`}
            onClick={() => onChangeViewMode('translation')}
          >
            僅看{targetLanguage}
          </button>
          <button
            id="btn-view-verbatim"
            type="button"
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

      <div className="segment-list">
        {segments.map((seg) => (
          <article key={seg.id} className="segment-item">
            <div className="segment-meta">
              <span>[{seg.formattedTime}]</span>
              {seg.detectedLanguage && <span>{seg.detectedLanguage}</span>}
            </div>

            {viewMode !== 'translation' && (
              <p className="segment-verbatim">{seg.verbatimText}</p>
            )}

            {viewMode !== 'verbatim' && (
              <div
                className={`segment-translation ${
                  viewMode === 'translation' ? 'is-only' : ''
                }`}
              >
                {seg.translationStatus === 'done' && seg.translatedText ? (
                  seg.translatedText
                ) : seg.translationStatus === 'error' ? (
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
                  <span className="translation-pending">同步翻譯為{targetLanguage}中⋯</span>
                )}
              </div>
            )}
          </article>
        ))}

        {isLive && (
          <div className="interim-card" aria-live="polite">
            <div style={{ flex: 1 }}>{renderLiveStatusCard()}</div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </section>
  );
};
