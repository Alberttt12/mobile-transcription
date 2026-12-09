import React from 'react';
import { Download, Mic, Plus, Share2, ShieldCheck, Square } from 'lucide-react';
import {
  getInputLanguageLabel,
  type InputLanguageMode,
  type RecorderPhase,
} from '../types/recording';
import { formatElapsedTimestamp } from '../utils/pcmUtils';

interface RecorderDockProps {
  phase: RecorderPhase;
  elapsedMs: number;
  audioRms: number;
  isWakeLockActive: boolean;
  hasContent: boolean;
  inputLanguage: InputLanguageMode;
  onChangeInputLanguage: (mode: InputLanguageMode) => void;
  onStartRecording: () => void;
  onStopRecording: () => void;
  onNewSession: () => void;
  onShareReport: () => void;
  onDownloadMarkdown: () => void;
}

const INPUT_LANG_OPTIONS: Array<{ id: InputLanguageMode; label: string }> = [
  { id: 'en-US', label: '英文 EN' },
  { id: 'de-DE', label: '德文 DE' },
  { id: 'en-de', label: '英+德' },
  { id: 'auto', label: '自動' },
];

const BAR_WEIGHTS = [
  0.35, 0.5, 0.72, 0.45, 0.9, 0.65, 1.0, 0.8, 0.55, 0.95, 0.7, 0.88, 0.6, 0.92,
  0.5, 0.76, 0.64, 0.42,
];

export const RecorderDock: React.FC<RecorderDockProps> = ({
  phase,
  elapsedMs,
  audioRms,
  isWakeLockActive,
  hasContent,
  inputLanguage,
  onChangeInputLanguage,
  onStartRecording,
  onStopRecording,
  onNewSession,
  onShareReport,
  onDownloadMarkdown,
}) => {
  const isActive = phase === 'CONNECTING' || phase === 'RECORDING';
  const isFinalizing = phase === 'FINALIZING';

  return (
    <footer className="recorder-dock">
      <div className="dock-status-row">
        <div className="timer-group">
          <span className="timer-readout" id="recorder-timer-readout">
            {formatElapsedTimestamp(elapsedMs)}
          </span>
          {isActive && (
            <span className="wake-badge">
              收音：{getInputLanguageLabel(inputLanguage)}
            </span>
          )}
          {isActive && isWakeLockActive && (
            <span className="wake-badge" title="螢幕防休眠保護已啟用">
              <ShieldCheck size={12} />
              常亮
            </span>
          )}
        </div>

        {isActive ? (
          <div className="waveform-bars" aria-hidden="true">
            {BAR_WEIGHTS.map((w, idx) => {
              const level = Math.max(0.16, Math.min(1, audioRms * w * 1.35));
              const heightPx = Math.round(4 + level * 18);
              const isHot = level > 0.36;
              return (
                <span
                  key={idx}
                  className={`wave-bar ${isHot ? 'is-hot' : ''}`}
                  style={{ height: `${heightPx}px` }}
                />
              );
            })}
          </div>
        ) : (
          <div
            className="input-lang-switcher"
            role="radiogroup"
            aria-label="選擇主要語音輸入語言"
          >
            {INPUT_LANG_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                id={`btn-input-lang-${opt.id}`}
                type="button"
                role="radio"
                aria-checked={inputLanguage === opt.id}
                disabled={isFinalizing}
                className={`input-lang-btn ${
                  inputLanguage === opt.id ? 'is-active' : ''
                }`}
                onClick={() => onChangeInputLanguage(opt.id)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="dock-controls-row">
        {!isActive && hasContent && (
          <button
            id="btn-new-session"
            type="button"
            className="dock-side-btn"
            disabled={isFinalizing}
            onClick={onNewSession}
            title="開新錄音"
          >
            <Plus size={18} />
          </button>
        )}

        {isActive ? (
          <button
            id="btn-stop-recording"
            type="button"
            className="primary-rec-btn is-stopping"
            onClick={onStopRecording}
          >
            <Square size={17} fill="currentColor" />
            <span>停止並極速總結</span>
          </button>
        ) : (
          <button
            id="btn-start-recording"
            type="button"
            className="primary-rec-btn"
            disabled={isFinalizing}
            onClick={onStartRecording}
          >
            <Mic size={19} />
            <span>
              {isFinalizing
                ? '5 秒內極速收尾中⋯'
                : hasContent
                ? '重新開始錄音'
                : '點擊開始錄音'}
            </span>
          </button>
        )}

        {!isActive && hasContent && (
          <>
            <button
              id="btn-share-report"
              type="button"
              className="dock-side-btn"
              disabled={isFinalizing}
              onClick={onShareReport}
              title="分享至 LINE / 備忘錄或複製全文"
            >
              <Share2 size={17} />
              <span>分享</span>
            </button>
            <button
              id="btn-download-md"
              type="button"
              className="dock-side-btn"
              disabled={isFinalizing}
              onClick={onDownloadMarkdown}
              title="下載 Markdown 檔案"
              aria-label="下載 Markdown"
            >
              <Download size={17} />
            </button>
          </>
        )}
      </div>
    </footer>
  );
};
