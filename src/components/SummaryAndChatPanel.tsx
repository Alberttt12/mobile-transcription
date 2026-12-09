import React, { useState } from 'react';
import { Copy, MessageSquareText, Send } from 'lucide-react';
import type { ChatMessage, SummaryTemplate } from '../types/recording';
import { MarkdownBlock } from './MarkdownBlock';

interface SummaryAndChatPanelProps {
  summaryMarkdown: string;
  isSummarizing: boolean;
  template: SummaryTemplate;
  onChangeTemplate: (tpl: SummaryTemplate) => void;
  onCopySummary: () => void;
  chatMessages: ChatMessage[];
  isAskingQuestion: boolean;
  onAskQuestion: (question: string) => void;
}

const TEMPLATES: Array<{ id: SummaryTemplate; label: string }> = [
  { id: 'meeting', label: '會議與討論' },
  { id: 'lecture', label: '演講與課程' },
  { id: 'memo', label: '隨手靈感' },
];

const QUICK_QUESTIONS = [
  '列出所有提到的數字、日期與關鍵時間點',
  '整理成 3 行可直接傳到 LINE 群組的結論',
  '這段錄音有哪些尚未解決的問題或風險？',
];

export const SummaryAndChatPanel: React.FC<SummaryAndChatPanelProps> = ({
  summaryMarkdown,
  isSummarizing,
  template,
  onChangeTemplate,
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
        <div className="template-pills" role="group" aria-label="總結模板切換">
          {TEMPLATES.map((tpl) => (
            <button
              key={tpl.id}
              id={`btn-template-${tpl.id}`}
              type="button"
              disabled={isSummarizing}
              className={`template-pill ${template === tpl.id ? 'is-active' : ''}`}
              onClick={() => onChangeTemplate(tpl.id)}
            >
              {tpl.label}
            </button>
          ))}
        </div>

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

      <div className="summary-card">
        {summaryMarkdown ? (
          <MarkdownBlock markdown={summaryMarkdown} />
        ) : (
          <p style={{ color: 'var(--ink-muted)', fontSize: '0.88rem' }}>
            {isSummarizing
              ? '正在以 Gemini 3.5 Flash-Lite 極速串流產出總結⋯'
              : '錄音結束後將自動在 5 秒內產出結構化總結。'}
          </p>
        )}
      </div>

      <div className="qa-section">
        <div className="qa-header">
          <MessageSquareText size={14} />
          <span>向這段錄音追問細節</span>
        </div>

        <div className="quick-prompts">
          {QUICK_QUESTIONS.map((q, idx) => (
            <button
              key={idx}
              id={`btn-quick-q-${idx}`}
              type="button"
              disabled={isAskingQuestion || isSummarizing}
              className="quick-prompt-chip"
              onClick={() => onAskQuestion(q)}
            >
              {q}
            </button>
          ))}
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
};
