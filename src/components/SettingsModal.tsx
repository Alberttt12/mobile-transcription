import React, { useState } from 'react';
import { CheckCircle2, Eye, EyeOff, ExternalLink, X } from 'lucide-react';
import type {
  AppSettings,
  InputLanguageMode,
  SummaryTemplate,
  TargetLanguage,
} from '../types/recording';
import { verifyGeminiApiKey } from '../services/geminiTextService';

interface SettingsModalProps {
  isOpen: boolean;
  settings: AppSettings;
  onSave: (next: AppSettings) => void;
  onClose: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  settings,
  onSave,
  onClose,
}) => {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [showKey, setShowKey] = useState(false);
  const [testState, setTestState] = useState<'idle' | 'testing' | 'ok' | 'fail'>('idle');
  const [testMessage, setTestMessage] = useState('');

  if (!isOpen) return null;

  const handleTestKey = async () => {
    setTestState('testing');
    setTestMessage('');
    try {
      const t0 = performance.now();
      await verifyGeminiApiKey(draft.apiKey);
      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      setTestState('ok');
      setTestMessage(`連線成功（Gemini 3.5 Flash-Lite 回應 ${elapsed}s）`);
    } catch (err) {
      setTestState('fail');
      setTestMessage(
        err instanceof Error ? err.message : 'API Key 驗證失敗，請確認金鑰是否正確。'
      );
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave({
      ...draft,
      apiKey: draft.apiKey.trim(),
    });
    onClose();
  };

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
            <option value="de-DE">德文 Deutsch（de-DE・鎖定德文模型偏置）</option>
            <option value="en-de">英德雙語穿插（en-US + de-DE）</option>
            <option value="auto">自動偵測多國語言（Auto-detect）</option>
          </select>
          <p className="field-hint">
            亦可直接於主畫面錄音鍵上方一鍵切換「英文 EN / 德文 DE」。指定語言可大幅減少雜音環境下的誤判。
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
          <label className="field-label" htmlFor="select-default-template">
            預設總結風格模板
          </label>
          <select
            id="select-default-template"
            className="select-input"
            value={draft.defaultTemplate}
            onChange={(e) =>
              setDraft({
                ...draft,
                defaultTemplate: e.target.value as SummaryTemplate,
              })
            }
          >
            <option value="lecture">演講與課程（預設・條列主要重點 + 觀點脈絡 + 專有名詞數據）</option>
            <option value="meeting">會議與討論（條列主要重點 + 決策細節 + 待辦 Action Items）</option>
            <option value="memo">隨手靈感筆記（條列主要重點 + 脈絡整理 + 下一步）</option>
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
            直接注入 Gemini 3.5 Transcribe Live 語音偏置引擎，大幅提升人名、公司縮寫與技術術語辨識率。
          </p>
        </div>

        <button id="btn-save-settings" type="submit" className="solid-btn">
          儲存設定
        </button>

        {(window.location.hostname === 'localhost' ||
          window.location.hostname === '127.0.0.1') && (
          <a
            id="link-download-source-zip"
            href="./mobile-transcription-source.zip"
            download="mobile-transcription-source.zip"
            className="subtle-link"
            style={{ textAlign: 'center', marginTop: '0.15rem' }}
          >
            下載完整專案原始碼包 (.zip，供本機一鍵上傳 GitHub)
          </a>
        )}
      </form>
    </div>
  );
};
