import React, { useEffect, useMemo, useState } from 'react';
import { Search, Trash2, X } from 'lucide-react';
import { formatUsd } from '../services/usageMonitor';
import type { RecordingSessionRecord } from '../types/recording';
import { formatElapsedTimestamp } from '../utils/pcmUtils';

interface HistoryDrawerProps {
  isOpen: boolean;
  records: RecordingSessionRecord[];
  activeRecordId: string | null;
  onClose: () => void;
  onSelectRecord: (record: RecordingSessionRecord) => void;
  onDeleteRecord: (id: string) => void;
  onClearAll: () => void;
}

export const HistoryDrawer: React.FC<HistoryDrawerProps> = React.memo(({
  isOpen,
  records,
  activeRecordId,
  onClose,
  onSelectRecord,
  onDeleteRecord,
  onClearAll,
}) => {
  const [query, setQuery] = useState('');
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const handleClose = () => {
    setConfirmClearAll(false);
    setConfirmDeleteId(null);
    onClose();
  };

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setConfirmClearAll(false);
        setConfirmDeleteId(null);
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return records;
    return records.filter((rec) => {
      if (rec.title.toLowerCase().includes(q)) return true;
      if (rec.summaryMarkdown.toLowerCase().includes(q)) return true;
      return rec.segments.some(
        (s) =>
          s.verbatimText.toLowerCase().includes(q) ||
          s.translatedText.toLowerCase().includes(q)
      );
    });
  }, [records, query]);

  if (!isOpen) return null;

  return (
    <div className="backdrop" onClick={handleClose} role="dialog" aria-modal="true" aria-label="本機歷史紀錄">
      <div className="sheet-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2 className="modal-title">本機文字紀錄（{records.length}）</h2>
          <div style={{ display: 'flex', gap: '0.4rem' }}>
            {records.length > 0 && (
              <button
                id="btn-clear-all-history"
                type="button"
                className="icon-btn"
                style={{
                  height: '34px',
                  fontSize: '0.76rem',
                  color: 'var(--signal-rec)',
                  borderColor: confirmClearAll ? 'var(--signal-rec)' : undefined,
                  fontWeight: confirmClearAll ? 700 : undefined,
                }}
                onClick={() => {
                  if (!confirmClearAll) {
                    setConfirmClearAll(true);
                    setConfirmDeleteId(null);
                    return;
                  }
                  setConfirmClearAll(false);
                  onClearAll();
                }}
              >
                {confirmClearAll ? '確認清空？' : '清空全部'}
              </button>
            )}
            <button
              id="btn-close-history"
              type="button"
              className="icon-btn"
              style={{ height: '34px', minWidth: '34px', padding: 0 }}
              onClick={handleClose}
              aria-label="關閉歷史紀錄"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="qa-input-row">
          <Search size={15} style={{ color: 'var(--ink-muted)' }} />
          <input
            id="input-history-search"
            type="search"
            className="qa-input"
            placeholder="搜尋過往會議逐字稿、繁中翻譯或總結⋯"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        {filtered.length === 0 ? (
          <p style={{ color: 'var(--ink-muted)', fontSize: '0.86rem', textAlign: 'center', padding: '1.5rem 0' }}>
            {records.length === 0
              ? '尚無歷史紀錄（所有紀錄僅以純文字存於手機本機，不佔音檔空間）。'
              : '找不到符合關鍵字的紀錄。'}
          </p>
        ) : (
          <div className="history-list">
            {filtered.map((rec) => {
              const dateStr = new Date(rec.createdAt).toLocaleString('zh-TW', {
                month: '2-digit',
                day: '2-digit',
                hour: '2-digit',
                minute: '2-digit',
                hour12: false,
              });
              const previewText =
                rec.segments[0]?.translatedText ||
                rec.segments[0]?.verbatimText ||
                rec.summaryMarkdown;

              return (
                <div
                  key={rec.id}
                  className={`history-card ${
                    rec.id === activeRecordId ? 'is-selected' : ''
                  }`}
                >
                  <button
                    type="button"
                    className="history-info"
                    onClick={() => {
                      onSelectRecord(rec);
                      handleClose();
                    }}
                  >
                    <div className="history-title">{rec.title}</div>
                    <div className="history-preview">{previewText}</div>
                    <div className="history-meta">
                      <span>{dateStr}</span>
                      <span>長度 {formatElapsedTimestamp(rec.durationMs)}</span>
                      <span>{rec.segments.length} 段</span>
                      {rec.transcriptionMode === 'eco' && (
                        <span style={{ color: 'var(--signal-fast)' }}>🌱 省額度</span>
                      )}
                      {rec.latencyMetrics?.vadSavedPercent !== undefined &&
                        rec.latencyMetrics.vadSavedPercent > 0 && (
                          <span style={{ color: 'var(--signal-fast)' }}>
                            省流 {rec.latencyMetrics.vadSavedPercent}%
                          </span>
                        )}
                      {rec.latencyMetrics?.stopToCompleteMs !== undefined && (
                        <span style={{ color: 'var(--signal-fast)' }}>
                          ⚡ {(rec.latencyMetrics.stopToCompleteMs / 1000).toFixed(1)}s
                        </span>
                      )}
                      {rec.estimatedCostUsd !== undefined && rec.estimatedCostUsd > 0 && (
                        <span>~{formatUsd(rec.estimatedCostUsd, 'pill')}</span>
                      )}
                    </div>
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    style={{
                      height: '32px',
                      minWidth: confirmDeleteId === rec.id ? '58px' : '32px',
                      padding: confirmDeleteId === rec.id ? '0 0.45rem' : 0,
                      color: confirmDeleteId === rec.id ? 'var(--signal-rec)' : undefined,
                      borderColor:
                        confirmDeleteId === rec.id ? 'var(--signal-rec)' : undefined,
                      fontSize: '0.72rem',
                      fontWeight: confirmDeleteId === rec.id ? 700 : undefined,
                    }}
                    onClick={() => {
                      if (confirmDeleteId !== rec.id) {
                        setConfirmDeleteId(rec.id);
                        setConfirmClearAll(false);
                        return;
                      }
                      setConfirmDeleteId(null);
                      onDeleteRecord(rec.id);
                    }}
                    aria-label={
                      confirmDeleteId === rec.id
                        ? `確認刪除 ${rec.title}`
                        : `刪除 ${rec.title}`
                    }
                  >
                    {confirmDeleteId === rec.id ? '確認刪除' : <Trash2 size={14} />}
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
});
