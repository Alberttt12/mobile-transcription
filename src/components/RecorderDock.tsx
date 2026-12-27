import React, { useRef } from 'react';
import {
  Download,
  Leaf,
  Mic,
  Pause,
  Play,
  Plus,
  Share2,
  ShieldCheck,
  Square,
  Upload,
  X,
  Zap,
} from 'lucide-react';
import {
  FAST_TEXT_MODEL,
  LIVE_TRANSCRIBE_MODEL,
  getGeminiModelDisplayName,
} from '../config/geminiConfig';
import {
  getInputLanguageLabel,
  type InputLanguageMode,
  type RecorderPhase,
  type TranscriptionMode,
} from '../types/recording';
import {
  formatElapsedTimestamp,
  normalizeAudioRmsForMeter,
} from '../utils/pcmUtils';

interface RecorderDockProps {
  phase: RecorderPhase;
  elapsedMs: number;
  audioRms: number;
  isWakeLockActive: boolean;
  hasContent: boolean;
  inputLanguage: InputLanguageMode;
  transcriptionMode: TranscriptionMode;
  vadEnabled: boolean;
  isVadSpeaking: boolean;
  vadSavedPercent: number;
  isImportingAudio?: boolean;
  onChangeInputLanguage: (mode: InputLanguageMode) => void;
  onChangeTranscriptionMode: (mode: TranscriptionMode) => void;
  onToggleVadEnabled: () => void;
  onStartRecording: () => void;
  onCancelConnecting: () => void;
  onPauseRecording?: () => void;
  onResumeRecording?: () => void;
  onStopRecording: () => void;
  onNewSession: () => void;
  onImportAudioFile?: (file: File) => void;
  onCancelImport?: () => void;
  onShareReport: () => void;
  onDownloadMarkdown: () => void;
}

export const INPUT_LANG_OPTIONS: Array<{ id: InputLanguageMode; label: string }> = [
  { id: 'en-US', label: '英文 EN' },
  { id: 'de-DE', label: '德文 DE' },
  { id: 'fr-FR', label: '法文 FR' },
  { id: 'auto', label: '自動' },
];

const BAR_WEIGHTS = [
  0.35, 0.5, 0.72, 0.45, 0.9, 0.65, 1.0, 0.8, 0.55, 0.95, 0.7, 0.88, 0.6, 0.92,
  0.5, 0.76, 0.64, 0.42,
];

export const RecorderDock: React.FC<RecorderDockProps> = React.memo(({
  phase,
  elapsedMs,
  audioRms,
  isWakeLockActive,
  hasContent,
  inputLanguage,
  transcriptionMode,
  vadEnabled,
  isVadSpeaking,
  vadSavedPercent,
  isImportingAudio = false,
  onChangeInputLanguage,
  onChangeTranscriptionMode,
  onToggleVadEnabled,
  onStartRecording,
  onCancelConnecting,
  onPauseRecording,
  onResumeRecording,
  onStopRecording,
  onNewSession,
  onImportAudioFile,
  onCancelImport,
  onShareReport,
  onDownloadMarkdown,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isConnecting = phase === 'CONNECTING';
  const isRecording = phase === 'RECORDING';
  const isPaused = phase === 'PAUSED';
  const isActive = isConnecting || isRecording || isPaused;
  const isFinalizing = phase === 'FINALIZING';
  const isVadFilteringActive = transcriptionMode === 'eco' || vadEnabled;
  const isQuickInputLanguage = INPUT_LANG_OPTIONS.some(
    (opt) => opt.id === inputLanguage
  );
  const normalizedMeter = normalizeAudioRmsForMeter(audioRms);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file && onImportAudioFile) {
      onImportAudioFile(file);
    }
  };

  return (
    <footer className="recorder-dock">
      {onImportAudioFile && (
        <input
          ref={fileInputRef}
          id="input-import-audio"
          type="file"
          accept="audio/*,.mp3,.m4a,.wav,.webm,.ogg,.aac,.flac"
          style={{ display: 'none' }}
          onChange={handleFileChange}
        />
      )}

      {!isActive && (
        <div className="dock-mode-row">
          <div
            className="mode-pill-switcher"
            role="radiogroup"
            aria-label="選擇轉錄與省流模式"
          >
            <button
              id="btn-mode-live"
              type="button"
              role="radio"
              aria-checked={transcriptionMode === 'live'}
              disabled={isFinalizing}
              className={`mode-pill-btn ${
                transcriptionMode === 'live' ? 'is-active is-live-mode' : ''
              }`}
              onClick={() => onChangeTranscriptionMode('live')}
              title={`${getGeminiModelDisplayName(LIVE_TRANSCRIBE_MODEL)} 邊講邊逐字跳動`}
            >
              <Zap size={12} />
              <span>極速逐字</span>
            </button>

            <button
              id="btn-mode-eco"
              type="button"
              role="radio"
              aria-checked={transcriptionMode === 'eco'}
              disabled={isFinalizing}
              className={`mode-pill-btn ${
                transcriptionMode === 'eco' ? 'is-active is-eco-mode' : ''
              }`}
              onClick={() => onChangeTranscriptionMode('eco')}
              title={`本地 VAD 停頓斷句 + ${getGeminiModelDisplayName(FAST_TEXT_MODEL)} 合併轉譯，省下約 80% 額度`}
            >
              <Leaf size={12} />
              <span>超省額度</span>
            </button>
          </div>

          {transcriptionMode === 'live' ? (
            <button
              id="btn-toggle-vad"
              type="button"
              disabled={isFinalizing}
              className={`vad-toggle-chip ${vadEnabled ? 'is-on' : ''}`}
              onClick={onToggleVadEnabled}
              title="開啟後於安靜時自動暫停傳送音訊封包，節省 25%~45% 音訊 Token"
            >
              <ShieldCheck size={12} />
              <span>VAD 省流：{vadEnabled ? '開' : '關'}</span>
            </button>
          ) : (
            <span
              className="vad-toggle-chip is-on is-locked"
              title="超省額度模式自動啟用本地 VAD 斷句，省下約 80% API 費用"
            >
              <ShieldCheck size={12} />
              <span>VAD 斷句・省 ~80%</span>
            </span>
          )}
        </div>
      )}

      <div className="dock-status-row">
        <div className="timer-group">
          <span className="timer-readout" id="recorder-timer-readout">
            {formatElapsedTimestamp(elapsedMs)}
          </span>
          {(isActive || !isQuickInputLanguage) && (
            <span
              className="wake-badge"
              title={!isActive ? '目前使用設定頁面所選的輸入語言' : undefined}
            >
              {getInputLanguageLabel(inputLanguage)}
            </span>
          )}
          {isActive && !isPaused && isVadFilteringActive && (
            <span
              className={`wake-badge ${
                isVadSpeaking ? 'is-vad-speaking' : 'is-vad-saving'
              }`}
              title="本地 VAD 靜音省流狀態"
            >
              {transcriptionMode === 'eco' ? <Leaf size={11} /> : <ShieldCheck size={11} />}
              {isVadSpeaking
                ? '人聲收音'
                : vadSavedPercent > 0
                ? `省流 ${vadSavedPercent}%`
                : '靜音省流'}
            </span>
          )}
          {isActive && !isPaused && isWakeLockActive && (
            <span className="wake-badge" title="螢幕防休眠保護已啟用">
              常亮
            </span>
          )}
        </div>

        {isPaused ? (
          <span className="wake-badge is-paused-badge">錄音已暫停</span>
        ) : isActive ? (
          <div className="waveform-bars" aria-hidden="true">
            {BAR_WEIGHTS.map((w, idx) => {
              const level = Math.max(0.16, Math.min(1, 0.16 + normalizedMeter * 0.84 * w));
              const heightPx = Math.round(4 + level * 18);
              const isHot =
                normalizedMeter > 0.15 &&
                level > 0.28 &&
                (!isVadFilteringActive || isVadSpeaking);
              const isEcoHot = isHot && transcriptionMode === 'eco';
              return (
                <span
                  key={idx}
                  className={`wave-bar${isHot ? ' is-hot' : ''}${isEcoHot ? ' is-eco' : ''}`}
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
        {!isActive && hasContent && !isImportingAudio && (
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

        {!isActive && !isFinalizing && !hasContent && onImportAudioFile && (
          <button
            id="btn-import-audio"
            type="button"
            className="dock-side-btn"
            onClick={() => fileInputRef.current?.click()}
            title="匯入音檔轉錄（MP3 / M4A / WAV）"
            aria-label="匯入音檔轉錄"
          >
            <Upload size={17} />
          </button>
        )}

        {isConnecting ? (
          <>
            <button
              id="btn-connecting-status"
              type="button"
              className="primary-rec-btn is-stopping"
              disabled
            >
              <span>連線準備中⋯</span>
            </button>
            <button
              id="btn-cancel-connecting"
              type="button"
              className="dock-side-btn"
              onClick={onCancelConnecting}
              title="取消連線"
            >
              <X size={16} />
              <span>取消</span>
            </button>
          </>
        ) : isPaused ? (
          <>
            {onResumeRecording && (
              <button
                id="btn-resume-recording"
                type="button"
                className="primary-rec-btn is-resume"
                onClick={onResumeRecording}
              >
                <Play size={17} fill="currentColor" />
                <span>繼續錄音</span>
              </button>
            )}
            <button
              id="btn-stop-recording"
              type="button"
              className="dock-side-btn"
              onClick={onStopRecording}
              title="結束錄音並產出總結"
            >
              <Square size={15} fill="currentColor" />
              <span>結束並總結</span>
            </button>
          </>
        ) : isRecording ? (
          <>
            {onPauseRecording && (
              <button
                id="btn-pause-recording"
                type="button"
                className="dock-side-btn"
                onClick={onPauseRecording}
                title="暫停錄音"
                aria-label="暫停錄音"
              >
                <Pause size={17} fill="currentColor" />
                <span>暫停</span>
              </button>
            )}
            <button
              id="btn-stop-recording"
              type="button"
              className="primary-rec-btn is-stopping"
              onClick={onStopRecording}
            >
              <Square size={17} fill="currentColor" />
              <span>停止並極速總結</span>
            </button>
          </>
        ) : isImportingAudio ? (
          <>
            <button
              id="btn-importing-status"
              type="button"
              className="primary-rec-btn is-stopping"
              disabled
            >
              <span>匯入音檔轉錄中⋯</span>
            </button>
            {onCancelImport && (
              <button
                id="btn-cancel-import"
                type="button"
                className="dock-side-btn"
                onClick={onCancelImport}
                title="取消匯入轉錄"
              >
                <X size={16} />
                <span>取消</span>
              </button>
            )}
          </>
        ) : (
          <button
            id="btn-start-recording"
            type="button"
            className={`primary-rec-btn ${
              transcriptionMode === 'eco' ? 'is-eco-start' : ''
            }`}
            disabled={isFinalizing}
            onClick={onStartRecording}
          >
            {transcriptionMode === 'eco' ? <Leaf size={18} /> : <Mic size={19} />}
            <span>
              {isFinalizing
                ? '5 秒內極速收尾中⋯'
                : hasContent
                ? `重新錄音（${transcriptionMode === 'eco' ? '超省額度' : '極速逐字'}）`
                : `開始錄音（${transcriptionMode === 'eco' ? '超省額度' : '極速逐字'}）`}
            </span>
          </button>
        )}

        {!isActive && hasContent && !isImportingAudio && (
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
});
