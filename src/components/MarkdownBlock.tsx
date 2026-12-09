import React from 'react';

interface MarkdownBlockProps {
  markdown: string;
}

function renderInlineFormatting(line: string): React.ReactNode[] {
  const parts = line.split(/(\*\*[^*]+\*\*|\[\d{2}:\d{2}(?::\d{2})?\])/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (/^\[\d{2}:\d{2}(?::\d{2})?\]$/.test(part)) {
      return (
        <code
          key={idx}
          style={{
            fontFamily: 'var(--font-mono)',
            fontSize: '0.78em',
            backgroundColor: 'var(--bg-base)',
            padding: '0.1rem 0.35rem',
            borderRadius: '5px',
            color: 'var(--ink-secondary)',
          }}
        >
          {part}
        </code>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export const MarkdownBlock: React.FC<MarkdownBlockProps> = ({ markdown }) => {
  const lines = markdown.split('\n');
  const blocks: React.ReactNode[] = [];
  let currentList: string[] = [];

  const flushList = (keyPrefix: string) => {
    if (currentList.length === 0) return;
    blocks.push(
      <ul key={`ul-${keyPrefix}`}>
        {currentList.map((item, idx) => (
          <li key={idx}>{renderInlineFormatting(item)}</li>
        ))}
      </ul>
    );
    currentList = [];
  };

  lines.forEach((rawLine, index) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(String(index));
      return;
    }

    if (line.startsWith('### ')) {
      flushList(String(index));
      blocks.push(<h3 key={`h3-${index}`}>{line.slice(4)}</h3>);
      return;
    }

    if (line.startsWith('## ')) {
      flushList(String(index));
      blocks.push(<h3 key={`h2-${index}`}>{line.slice(3)}</h3>);
      return;
    }

    const bulletMatch = line.match(/^[-*•]\s+(.*)$/) || line.match(/^\d+\.\s+(.*)$/);
    if (bulletMatch) {
      currentList.push(bulletMatch[1]);
      return;
    }

    flushList(String(index));
    blocks.push(<p key={`p-${index}`}>{renderInlineFormatting(line)}</p>);
  });

  flushList('end');

  return <div className="md-prose">{blocks}</div>;
};
