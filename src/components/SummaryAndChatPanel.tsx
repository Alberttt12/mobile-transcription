import React, { useState } from 'react';
import { Copy, MessageSquareText, RefreshCw, Send, Sparkles } from 'lucide-react';
import {
  SUMMARY_AND_QA_MODEL,
  getGeminiModelDisplayName,
} from '../config/geminiConfig';
import type { ChatMessage } from '../types/recording';
import { MarkdownBlock } from './MarkdownBlock';

interface SummaryAndChatPanelProps {
  summaryMarkdown: string;
  isSummarizing: boolean;
  canRegenerateSummary: boolean;
  onRegenerateSummary: () => void;
  onCopySummary: () => void;
  chatMessages: ChatMessage[];
  isAskingQuestion: boolean;
  onAskQuestion: (question: string) => void;
}

export const SummaryAndChatPanel: React.FC<SummaryAndChatPanelProps> = React.memo(({
  summaryMarkdown,
  isSummarizing,
  canRegenerateSummary,
  onRegenerateSummary,
  onCopySummary,
  chatMessages,
  isAskingQuestion,
  onAskQuestion,
}) => {
  const [questionInput, setQuestionInput] = useState('');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = questionInput.trim();
    if (!trimmed || isAskingQuestion) return;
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
                }`}
              >
                {msg.role === 'assistant' ? (
                  <MarkdownBlock markdown={msg.content || '思考中⋯'} />
                ) : (
                  msg.content
                )}
              </div>
            ))}
          </div>
        )}

        <form className="qa-input-row" onSubmit={handleSubmit}>
          <input
            id="input-followup-question"
            type="text"
            className="qa-input"
            placeholder="輸入問題追問錄音內容（例如：預算數字是多少？）"
            value={questionInput}
            onChange={(e) => setQuestionInput(e.target.value)}
            disabled={isAskingQuestion}
          />
          <button
            id="btn-send-followup"
            type="submit"
            className="qa-send-btn"
            disabled={!questionInput.trim() || isAskingQuestion}
            aria-label="送出追問"
          >
            <Send size={15} />
          </button>
        </form>
      </div>
    </section>
  );
});
