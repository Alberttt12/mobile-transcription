import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Copy,
  Eye,
  EyeOff,
  ExternalLink,
  Leaf,
  Mic,
  Radio,
  ShieldCheck,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { APP_VERSION_LABEL } from '../config/appVersion';
import {
  FAST_TEXT_MODEL,
  LIVE_TRANSCRIBE_MODEL,
  getGeminiModelDisplayName,
} from '../config/geminiConfig';
import type {
  ApiRateTier,
  AppSettings,
  AudioCaptureProfile,
  InputLanguageMode,
  TargetLanguage,
  TranscriptionMode,
} from '../types/recording';
import { clearDebugLogs, formatDebugLogs } from '../services/debugLogger';
import { verifyGeminiApiKey } from '../services/geminiTextService';

interface SettingsModalProps {
  isOpen: boolean;
  settings: AppSettings;
  onSave: (next: AppSettings) => void;
  onClose: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = React.memo(({
  isOpen,
  settings,
  onSave,
  onClose,
}) => {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [showKey, setShowKey] = useState(false);
  const [testState, setTestState] = useState<'idle' | 'testing' | 'ok' | 'fail'>('idle');
  const [testMessage, setTestMessage] = useState('');
  const [showDebugLogs, setShowDebugLogs] = useState(false);
  const [debugLogsText, setDebugLogsText] = useState('');
  const [copiedLogs, setCopiedLogs] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleTestKey = async () => {
    setTestState('testing');
    setTestMessage('');
    try {
      const t0 = performance.now();
      await verifyGeminiApiKey(draft.apiKey);
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      setTestState('ok');
      setTestMessage(
        `連線成功（${getGeminiModelDisplayName(FAST_TEXT_MODEL)} 回應 ${elapsed}s）`
      );
    } catch (err) {
      setTestState('fail');
      setTestMessage(
        err instanceof Error ? err.message : 'API Key 驗證失敗，請確認金鑰是否正確。'
      );
    }
  };

  const handleModeSelect = (mode: TranscriptionMode) => {
    setDraft((prev) => ({
      ...prev,
      transcriptionMode: mode,
    }));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave({
      ...draft,
      apiKey: draft.apiKey.trim(),
    });
    onClose();
  };

  const isEco = draft.transcriptionMode === 'eco';

  return (
    <div className="backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="設定">
      <form className="sheet-modal" onClick={(e) => e.stopPropagation()} onSubmit={handleSubmit}>
        <div className="modal-header">
          <h2 className="modal-title">連線與偏好設定</h2>
          <button
            id="btn-close-settings"
            type="button"
            className="icon-btn"
            style={{ height: '34px', minWidth: '34px', padding: 0 }}
            onClick={onClose}
            aria-label="關閉設定"
          >
            <X size={16} />
          </button>
        </div>

        <div className="field-group">
          <div className="field-label">
            <label htmlFor="input-gemini-api-key">Gemini API Key（僅存於手機本機）</label>
            <a
              href="https://aistudio.google.com/apikey"
              target="_blank"
              rel="noreferrer"
              className="subtle-link"
              style={{ display: 'inline-flex', alignItems: 'center', gap: '3px' }}
            >
              取得金鑰 <ExternalLink size={12} />
            </a>
          </div>

          <div className="input-inline-group">
            <div style={{ position: 'relative', flex: 1 }}>
              <input
                id="input-gemini-api-key"
                type={showKey ? 'text' : 'password'}
                className="text-input"
                style={{ paddingRight: '2.4rem', fontFamily: 'var(--font-mono)' }}
                placeholder="AIzaSy..."
                value={draft.apiKey}
                onChange={(e) => setDraft({ ...draft, apiKey: e.target.value })}
                autoComplete="off"
              />
              <button
                id="btn-toggle-key-visibility"
                type="button"
                onClick={() => setShowKey((s) => !s)}
                style={{
                  position: 'absolute',
                  right: '0.6rem',
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--ink-muted)',
                }}
                aria-label={showKey ? '隱藏金鑰' : '顯示金鑰'}
              >
                {showKey ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>

            <button
              id="btn-test-api-key"
              type="button"
              className="icon-btn"
              style={{ height: 'auto', padding: '0 0.85rem' }}
              disabled={!draft.apiKey.trim() || testState === 'testing'}
              onClick={handleTestKey}
            >
              {testState === 'testing' ? '測試中⋯' : '測試連線'}
            </button>
          </div>

          {testMessage && (
            <p
              className="field-hint"
              style={{
                color:
                  testState === 'ok' ? 'var(--signal-fast)' : 'hsl(12, 95%, 74%)',
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
              }}
            >
              {testState === 'ok' && <CheckCircle2 size={14} />}
              {testMessage}
            </p>
          )}
          <p className="field-hint">
            音訊與文字皆由手機瀏覽器直連 Google 官方伺服器，零第三方伺服器中轉，確保最低延遲。
          </p>
        </div>

        <div className="field-group">
          <span className="field-label">轉錄引擎與 API 額度節省模式</span>
          <div className="settings-mode-grid" role="radiogroup" aria-label="轉錄模式">
            <button
              id="settings-mode-live"
              type="button"
              role="radio"
              aria-checked={!isEco}
              className={`settings-mode-card ${!isEco ? 'is-selected is-live' : ''}`}
              onClick={() => handleModeSelect('live')}
            >
              <div className="settings-mode-title">
                <Zap size={14} />
                <span>極速逐字模式</span>
              </div>
              <p className="settings-mode-desc">
                採用 {getGeminiModelDisplayName(LIVE_TRANSCRIBE_MODEL)} 邊講邊逐字跳動，適合重要會議與遠距收音（$10 約可錄 20～28 小時）。
              </p>
            </button>

            <button
              id="settings-mode-eco"
              type="button"
              role="radio"
              aria-checked={isEco}
              className={`settings-mode-card ${isEco ? 'is-selected is-eco' : ''}`}
              onClick={() => handleModeSelect('eco')}
            >
              <div className="settings-mode-title">
                <Leaf size={14} />
                <span>超省額度模式（省 ~80%）</span>
              </div>
              <p className="settings-mode-desc">
                本地 VAD 停頓斷句 ＋ {getGeminiModelDisplayName(FAST_TEXT_MODEL)} 一次合併轉譯，講完整句跳出（$10 約可錄 75～100 小時）。
              </p>
            </button>
          </div>

          <label className="vad-setting-row" htmlFor="checkbox-vad-enabled">
            <div className="vad-setting-copy">
              <span className="vad-setting-heading">
                <ShieldCheck size={14} />
                本地 VAD 靜音自動過濾（600ms 預緩衝防吃字）
              </span>
              <span className="field-hint">
                {isEco
                  ? '超省額度模式自動強制啟用本地 VAD 斷句，靜音期間 0 Token 消耗。'
                  : '啟用後沒人說話時自動暫停傳送音訊封包，省下 25%～45% 額度；若坐大講堂後排聲音極微弱可關閉。'}
              </span>
            </div>
            <input
              id="checkbox-vad-enabled"
              type="checkbox"
              className="vad-checkbox"
              checked={isEco ? true : draft.vadEnabled}
              disabled={isEco}
              onChange={(e) =>
                setDraft({ ...draft, vadEnabled: e.target.checked })
              }
            />
          </label>
        </div>

        <div className="field-group">
          <span className="field-label">麥克風收音環境</span>
          <div className="settings-mode-grid" role="radiogroup" aria-label="麥克風收音環境">
            <button
              id="settings-capture-standard"
              type="button"
              role="radio"
              aria-checked={(draft.audioCaptureProfile ?? 'standard') === 'standard'}
              className={`settings-mode-card ${
                (draft.audioCaptureProfile ?? 'standard') === 'standard'
                  ? 'is-selected is-live'
                  : ''
              }`}
              onClick={() =>
                setDraft({
                  ...draft,
                  audioCaptureProfile: 'standard' as AudioCaptureProfile,
                })
              }
            >
              <div className="settings-mode-title">
                <Mic size={14} />
                <span>標準人聲（預設）</span>
              </div>
              <p className="settings-mode-desc">
                啟用系統硬體人聲收音與降噪（iOS VPIO）＋ 90Hz 低頻過濾，適合一般對話、會議與安靜環境。
              </p>
            </button>

            <button
              id="settings-capture-broadcast"
              type="button"
              role="radio"
              aria-checked={draft.audioCaptureProfile === 'broadcast'}
              className={`settings-mode-card ${
                draft.audioCaptureProfile === 'broadcast' ? 'is-selected is-eco' : ''
              }`}
              onClick={() =>
                setDraft({
                  ...draft,
                  audioCaptureProfile: 'broadcast' as AudioCaptureProfile,
                })
              }
            >
              <div className="settings-mode-title">
                <Radio size={14} />
                <span>遠距／廣播（原音）</span>
              </div>
              <p className="settings-mode-desc">
                關閉瀏覽器降噪與自動壓縮，改用 130Hz 列車低頻濾波與平滑增益，適合火車廣播、大講堂與高底噪遠距收音。
              </p>
            </button>
          </div>
          <p className="field-hint">
            iPhone 使用者在列車上測試時，也請從控制中心確認「麥克風模式」為「標準」或「寬廣頻譜」（勿選「語音隔離」）。
          </p>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="select-input-language">
            主要聲音輸入語言（提高語音辨識準確率）
          </label>
          <select
            id="select-input-language"
            className="select-input"
            value={draft.inputLanguage}
            onChange={(e) =>
              setDraft({
                ...draft,
                inputLanguage: e.target.value as InputLanguageMode,
              })
            }
          >
            <option value="en-US">英文 English（en-US・鎖定英文模型偏置）</option>
            <option value="zh-TW">中文 繁體（cmn-Hant-TW・鎖定中文模型偏置）</option>
            <option value="zh-en">中英雙語穿插（cmn-Hant-TW + en-US）</option>
            <option value="ja-JP">日文 日本語（ja-JP・鎖定日文模型偏置）</option>
            <option value="de-DE">德文 Deutsch（de-DE・鎖定德文模型偏置）</option>
            <option value="fr-FR">法文 Français（fr-FR・鎖定法文模型偏置）</option>
            <option value="en-de">英德雙語穿插（en-US + de-DE）</option>
            <option value="auto">自動偵測多國語言（Auto-detect）</option>
          </select>
          <p className="field-hint">
            主畫面錄音鍵上方預設提供「英文 EN / 德文 DE / 法文 FR / 自動」快速切換，其他語言可於此處選擇。指定語言可大幅減少雜音環境下的誤判。
          </p>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="select-target-language">
            預設即時翻譯目標語言
          </label>
          <select
            id="select-target-language"
            className="select-input"
            value={draft.targetLanguage}
            onChange={(e) =>
              setDraft({
                ...draft,
                targetLanguage: e.target.value as TargetLanguage,
              })
            }
          >
            <option value="繁體中文">繁體中文（台灣慣用詞彙・預設）</option>
            <option value="English">English</option>
            <option value="日本語">日本語</option>
            <option value="한국어">한국어</option>
          </select>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="input-custom-vocab">
            自訂專有名詞詞庫（選填，以逗號分隔）
          </label>
          <textarea
            id="input-custom-vocab"
            rows={2}
            className="textarea-input"
            placeholder="例如：Antigravity, OKR, Kubernetes, 專案代號..."
            value={draft.customVocabulary}
            onChange={(e) =>
              setDraft({ ...draft, customVocabulary: e.target.value })
            }
          />
          <p className="field-hint">
            直接注入語音辨識偏置與提示詞，大幅提升人名、公司縮寫與技術術語辨識率（最多支援 1,000 組詞彙）。
          </p>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="select-api-rate-tier">
            API 速率與並行策略
          </label>
          <select
            id="select-api-rate-tier"
            className="select-input"
            value={draft.apiRateTier ?? 'auto'}
            onChange={(e) =>
              setDraft({
                ...draft,
                apiRateTier: e.target.value as ApiRateTier,
              })
            }
          >
            <option value="auto">
              智慧速率保護（預設・空閒極速、高頻／遇 429 自動降速）
            </option>
            <option value="paid">
              付費高速平行（最高 3 路平行轉譯・適合 Paid Tier 金鑰）
            </option>
          </select>
          <p className="field-hint">
            預設會在空閒時加速翻譯、連續高頻或遇 429 時自動切換保守間隔；若已綁定帳單可選「付費高速平行」。
          </p>
        </div>

        <button id="btn-save-settings" type="submit" className="solid-btn">
          儲存設定
        </button>

        <div className="settings-debug-section">
          <div className="settings-debug-row">
            <button
              id="btn-toggle-debug-logs"
              type="button"
              className="settings-debug-btn"
              onClick={() => {
                const next = !showDebugLogs;
                if (next) {
                  setDebugLogsText(formatDebugLogs());
                }
                setShowDebugLogs(next);
              }}
            >
              {showDebugLogs ? '隱藏收音與偵錯日誌' : '檢視收音與偵錯日誌'}
            </button>
            <button
              id="btn-copy-debug-logs"
              type="button"
              className="settings-debug-btn"
              onClick={async () => {
                const text = formatDebugLogs();
                setDebugLogsText(text);
                if (!text) return;
                try {
                  await navigator.clipboard.writeText(text);
                  setCopiedLogs(true);
                  setTimeout(() => setCopiedLogs(false), 2000);
                } catch {
                  setShowDebugLogs(true);
                }
              }}
            >
              <Copy size={12} />
              <span>{copiedLogs ? '已複製' : '複製日誌'}</span>
            </button>
            {showDebugLogs && (
              <button
                id="btn-clear-debug-logs"
                type="button"
                className="settings-debug-btn"
                onClick={() => {
                  clearDebugLogs();
                  setDebugLogsText('');
                }}
              >
                <Trash2 size={12} />
                <span>清除</span>
              </button>
            )}
          </div>
          {showDebugLogs && (
            <pre id="settings-debug-logs-pre" className="settings-debug-pre">
              {debugLogsText ||
                '（尚無日誌，錄音後將自動記錄麥克風實際設定與音量狀態）'}
            </pre>
          )}
        </div>

        <p id="settings-app-version" className="settings-version-footer">
          FlashNote {APP_VERSION_LABEL}
        </p>
      </form>
    </div>
  );
});
