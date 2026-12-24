import React, { useMemo } from 'react';

interface MarkdownBlockProps {
  markdown: string;
}

/**
 * Pure React inline markdown formatter supporting inline `code`, **bold**, and *italic*
 * without dangerouslySetInnerHTML.
 */
function renderInlineNodes(text: string, keyPrefix: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let matchIndex = 0;
  let match: RegExpExecArray | null = tokenRegex.exec(text);

  while (match !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    const tokenKey = `${keyPrefix}-tok-${matchIndex++}`;
    if (token.startsWith('`') && token.endsWith('`') && token.length >= 2) {
      nodes.push(<code key={tokenKey}>{token.slice(1, -1)}</code>);
    } else if (token.startsWith('**') && token.endsWith('**') && token.length >= 4) {
      nodes.push(<strong key={tokenKey}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*') && token.endsWith('*') && token.length >= 2) {
      nodes.push(<em key={tokenKey}>{token.slice(1, -1)}</em>);
    } else {
      nodes.push(token);
    }

    lastIndex = match.index + token.length;
    match = tokenRegex.exec(text);
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

function isTableDividerLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('-')) return false;
  const cells = trimmed
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|');
  return cells.length > 0 && cells.every((c) => /^:?-{3,}:?$/.test(c.trim()));
}

function splitTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

function buildMarkdownElements(markdown: string): React.ReactNode[] {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const elements: React.ReactNode[] = [];
  let keyCounter = 0;
  let i = 0;

  const nextKey = (prefix: string): string => `${prefix}-${keyCounter++}`;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block ```lang
    if (trimmed.startsWith('```')) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].trim().startsWith('```')) {
        i += 1;
      }
      elements.push(
        <pre key={nextKey('pre')}>
          <code>{codeLines.join('\n')}</code>
        </pre>
      );
      continue;
    }

    // Horizontal rule --- or ***
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      elements.push(<hr key={nextKey('hr')} />);
      i += 1;
      continue;
    }

    // Headings ####, ###, ##, #
    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = headingMatch[2].trim();
      const key = nextKey(`h${level}`);
      if (level <= 2) {
        elements.push(<h2 key={key}>{renderInlineNodes(content, key)}</h2>);
      } else if (level === 3) {
        elements.push(<h3 key={key}>{renderInlineNodes(content, key)}</h3>);
      } else {
        elements.push(<h4 key={key}>{renderInlineNodes(content, key)}</h4>);
      }
      i += 1;
      continue;
    }

    // Markdown table: header line with | followed by divider line
    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      isTableDividerLine(lines[i + 1])
    ) {
      const tableKey = nextKey('tbl');
      const headers = splitTableRow(line);
      i += 2;
      const bodyRows: string[][] = [];
      while (i < lines.length) {
        const rowTrimmed = lines[i].trim();
        if (!rowTrimmed || !rowTrimmed.includes('|')) break;
        bodyRows.push(splitTableRow(lines[i]));
        i += 1;
      }
      elements.push(
        <div key={tableKey} className="md-table-wrap">
          <table>
            <thead>
              <tr>
                {headers.map((cell, cIdx) => (
                  <th key={`${tableKey}-th-${cIdx}`}>
                    {renderInlineNodes(cell, `${tableKey}-th-${cIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bodyRows.map((row, rIdx) => (
                <tr key={`${tableKey}-tr-${rIdx}`}>
                  {headers.map((_, cIdx) => (
                    <td key={`${tableKey}-td-${rIdx}-${cIdx}`}>
                      {renderInlineNodes(
                        row[cIdx] ?? '',
                        `${tableKey}-td-${rIdx}-${cIdx}`
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Blockquote lines starting with >
    if (/^>\s?/.test(trimmed)) {
      const quoteKey = nextKey('bq');
      const quoteLines: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      elements.push(
        <blockquote key={quoteKey}>
          {renderInlineNodes(quoteLines.join(' '), quoteKey)}
        </blockquote>
      );
      continue;
    }

    // Unordered list items (-, *, •) with optional leading indentation for sub-items
    if (/^\s*[-*•]\s+/.test(line)) {
      const listKey = nextKey('ul');
      const items: Array<{ text: string; isSub: boolean }> = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        const rawLine = lines[i];
        const indent = rawLine.length - rawLine.trimStart().length;
        items.push({
          text: rawLine.trimStart().replace(/^[-*•]\s+/, ''),
          isSub: indent >= 2,
        });
        i += 1;
      }
      elements.push(
        <ul key={listKey}>
          {items.map((item, idx) => (
            <li
              key={`${listKey}-li-${idx}`}
              className={item.isSub ? 'md-sub-item' : undefined}
            >
              {renderInlineNodes(item.text, `${listKey}-li-${idx}`)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list items (1. , 2. , ...)
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const listKey = nextKey('ol');
      const items: Array<{ text: string; isSub: boolean }> = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        const rawLine = lines[i];
        const indent = rawLine.length - rawLine.trimStart().length;
        items.push({
          text: rawLine.trimStart().replace(/^\d+[.)]\s+/, ''),
          isSub: indent >= 2,
        });
        i += 1;
      }
      elements.push(
        <ol key={listKey}>
          {items.map((item, idx) => (
            <li
              key={`${listKey}-li-${idx}`}
              className={item.isSub ? 'md-sub-item' : undefined}
            >
              {renderInlineNodes(item.text, `${listKey}-li-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Default paragraph
    const pKey = nextKey('p');
    elements.push(<p key={pKey}>{renderInlineNodes(trimmed, pKey)}</p>);
    i += 1;
  }

  return elements;
}

/**
 * Lightweight pure-React Markdown renderer supporting fenced code blocks,
 * headings (#..####), blockquotes, horizontal rules, ordered/unordered lists
 * (including nested sub-items), tables, and inline emphasis/code.
 */
export const MarkdownBlock: React.FC<MarkdownBlockProps> = React.memo(({ markdown }) => {
  const elements = useMemo(
    () => (markdown && markdown.trim() ? buildMarkdownElements(markdown) : null),
    [markdown]
  );

  if (!elements) {
    return null;
  }

  return <div className="md-prose">{elements}</div>;
});
