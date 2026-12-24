import React, { useEffect, useRef, useState } from 'react';
import { Copy, MessageSquareText, RefreshCw, Send, Sparkles, Square } from 'lucide-react';
import {
  SUMMARY_AND_QA_MODEL,
  getGeminiModelDisplayName,
} from '../config/geminiConfig';
import type { ChatMessage } from '../types/recording';
import { MarkdownBlock } from './MarkdownBlock';

const QUICK_FOLLOWUP_CHIPS: ReadonlyArray<{ id: string; label: string; prompt: string }> = [
  { id: 'todos', label: '列出待辦事項', prompt: '請條列這段錄音提到的所有待辦事項、負責人與下一步行動。' },
  { id: 'decisions', label: '整理重要決議', prompt: '請整理這段錄音中的核心結論、決議與達成共識的事項。' },
  { id: 'numbers', label: '提取數字與時程', prompt: '請提取這段錄音中提到的所有關鍵數字、預算金額、指標與時間期限。' },
  { id: 'eli5', label: '白話重講重點', prompt: '請用最簡單易懂的白話，3～5 句話重新說明這段內容的核心重點。' },
];

interface SummaryAndChatPanelProps {
  summaryMarkdown: string;
  isSummarizing: boolean;
  canRegenerateSummary: boolean;
  hasTranscript?: boolean;
  onRegenerateSummary: () => void;
  onCancelSummary?: () => void;
  onCopySummary: () => void;
  chatMessages: ChatMessage[];
  isAskingQuestion: boolean;
  onAskQuestion: (question: string) => void;
  onCancelQuestion?: () => void;
}

export const SummaryAndChatPanel: React.FC<SummaryAndChatPanelProps> = React.memo(({
  summaryMarkdown,
  isSummarizing,
  canRegenerateSummary,
  hasTranscript = true,
  onRegenerateSummary,
  onCancelSummary,
  onCopySummary,
  chatMessages,
  isAskingQuestion,
  onAskQuestion,
  onCancelQuestion,
}) => {
  const [questionInput, setQuestionInput] = useState('');
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const prevChatCountRef = useRef(chatMessages.length);

  useEffect(() => {
    if (chatMessages.length > prevChatCountRef.current && chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    prevChatCountRef.current = chatMessages.length;
  }, [chatMessages.length]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = questionInput.trim();
    if (!trimmed || isAskingQuestion || !hasTranscript) return;
    setQuestionInput('');
    onAskQuestion(trimmed);
  };

  return (
    <section className="summary-panel" aria-label="AI 總結與追問">
      <div className="template-bar">
        <div className="qa-header">
          <Sparkles size={14} />
          <span>AI 重點總結</span>
        </div>

        <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
          {isSummarizing && onCancelSummary && (
            <button
              id="btn-cancel-summary"
              type="button"
              className="icon-btn"
              style={{
                height: '32px',
                fontSize: '0.76rem',
                color: 'var(--signal-amber)',
                borderColor: 'hsla(38, 92%, 56%, 0.4)',
              }}
              onClick={onCancelSummary}
            >
              <Square size={11} fill="currentColor" />
              停止產出
            </button>
          )}

          {canRegenerateSummary && (
            <button
              id="btn-regenerate-summary"
              type="button"
              className="icon-btn"
              style={{ height: '32px', fontSize: '0.76rem' }}
              disabled={isSummarizing}
              onClick={onRegenerateSummary}
            >
              <RefreshCw size={13} />
              {summaryMarkdown ? '重新總結' : '產生總結'}
            </button>
          )}

          {summaryMarkdown && (
            <button
              id="btn-copy-summary"
              type="button"
              className="icon-btn"
              style={{ height: '32px', fontSize: '0.76rem' }}
              onClick={onCopySummary}
            >
              <Copy size={13} />
              複製總結
            </button>
          )}
        </div>
      </div>

      <div className="summary-card">
        {summaryMarkdown ? (
          <MarkdownBlock markdown={summaryMarkdown} />
        ) : (
          <div>
            <p style={{ color: 'var(--ink-muted)', fontSize: '0.88rem' }}>
              {isSummarizing
                ? `正在以 ${getGeminiModelDisplayName(SUMMARY_AND_QA_MODEL)} 極速串流產出總結⋯`
                : canRegenerateSummary
                ? '尚未產出總結（可於上方或下方點擊重新產生，逐字稿已保留）。'
                : '錄音結束後將自動在 5 秒內產出結構化總結。'}
            </p>
            {!isSummarizing && canRegenerateSummary && (
              <button
                id="btn-regenerate-summary-inline"
                type="button"
                className="icon-btn"
                style={{ marginTop: '0.6rem', height: '34px', fontSize: '0.8rem' }}
                onClick={onRegenerateSummary}
              >
                <RefreshCw size={13} />
                <span>產生總結</span>
              </button>
            )}
          </div>
        )}
      </div>

      <div className="qa-section">
        <div className="qa-header">
          <MessageSquareText size={14} />
          <span>向這段錄音追問細節</span>
        </div>

        {chatMessages.length > 0 && (
          <div className="chat-thread">
            {chatMessages.map((msg) => (
              <div
                key={msg.id}
                className={`chat-bubble ${
                  msg.role === 'user' ? 'is-user' : 'is-assistant'
                } ${msg.isError ? 'is-error' : ''}`}
              >
                {msg.role === 'assistant' ? (
                  <MarkdownBlock markdown={msg.content || '思考中⋯'} />
                ) : (
                  msg.content
                )}
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>
        )}

        <div className="qa-quick-chips" role="group" aria-label="快捷追問">
          {QUICK_FOLLOWUP_CHIPS.map((chip) => (
            <button
              key={chip.id}
              id={`btn-quick-qa-${chip.id}`}
              type="button"
              className="qa-chip-btn"
              disabled={!hasTranscript || isAskingQuestion}
              onClick={() => onAskQuestion(chip.prompt)}
            >
              {chip.label}
            </button>
          ))}
        </div>

        <form className="qa-input-row" onSubmit={handleSubmit}>
          <input
            id="input-followup-question"
            type="text"
            className="qa-input"
            placeholder={
              hasTranscript
                ? '輸入問題追問錄音內容（例如：預算數字是多少？）'
                : '尚無逐字稿可供追問'
            }
            value={questionInput}
            onChange={(e) => setQuestionInput(e.target.value)}
            disabled={!hasTranscript || isAskingQuestion}
          />
          {isAskingQuestion && onCancelQuestion ? (
            <button
              id="btn-cancel-followup"
              type="button"
              className="qa-send-btn"
              style={{
                backgroundColor: 'var(--signal-amber)',
                color: 'var(--bg-base)',
              }}
              onClick={onCancelQuestion}
              aria-label="停止回覆"
              title="停止回覆"
            >
              <Square size={13} fill="currentColor" />
            </button>
          ) : (
            <button
              id="btn-send-followup"
              type="submit"
              className="qa-send-btn"
              disabled={!hasTranscript || !questionInput.trim() || isAskingQuestion}
              aria-label="送出追問"
            >
              <Send size={15} />
            </button>
          )}
        </form>
      </div>
    </section>
  );
});
