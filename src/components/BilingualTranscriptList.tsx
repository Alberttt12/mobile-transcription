import React, { useEffect, useRef } from 'react';
import { Copy, RefreshCw } from 'lucide-react';
import type {
  RecorderPhase,
  TargetLanguage,
  TranscriptSegment,
  TranscriptViewMode,
} from '../types/recording';

interface BilingualTranscriptListProps {
  segments: TranscriptSegment[];
  interimText: string;
  phase: RecorderPhase;
  targetLanguage: TargetLanguage;
  viewMode: TranscriptViewMode;
  onChangeViewMode: (mode: TranscriptViewMode) => void;
  onRetryTranslation: (segmentId: string) => void;
  onCopyTranscript: () => void;
}

export const BilingualTranscriptList: React.FC<BilingualTranscriptListProps> = ({
  segments,
  interimText,
  phase,
  targetLanguage,
  viewMode,
  onChangeViewMode,
  onRetryTranslation,
  onCopyTranscript,
}) => {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const isLive = phase === 'CONNECTING' || phase === 'RECORDING';

  useEffect(() => {
    if (isLive && bottomRef.current) {
      bottomRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [segments.length, interimText, isLive]);

  return (
    <section aria-label="即時雙語逐字稿" style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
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
                  <span className="translation-pending">
                    翻譯失敗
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
            <div style={{ flex: 1 }}>
              {interimText ? (
                <>
                  <span>{interimText}</span>
                  <span className="live-cursor" />
                </>
              ) : (
                <span style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>
                  {phase === 'CONNECTING'
                    ? '音訊預緩衝已啟動，可直接開始說話⋯'
                    : '正在聆聽語音，邊講邊轉逐字稿與翻譯⋯'}
                </span>
              )}
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </section>
  );
};
