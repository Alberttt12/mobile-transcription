import { formatUsd } from '../services/usageMonitor';
import {
  getTranscriptionModeLabel,
  type RecordingSessionRecord,
} from '../types/recording';
import { formatElapsedTimestamp } from './pcmUtils';

export function buildMarkdownReport(record: RecordingSessionRecord): string {
  const dateStr = new Date(record.createdAt).toLocaleString('zh-TW', {
    hour12: false,
  });
  const durationStr = formatElapsedTimestamp(record.durationMs);

  const lines: string[] = [
    `# ${record.title}`,
    `- 錄音時間：${dateStr}（長度 ${durationStr}）`,
  ];

  if (record.transcriptionMode) {
    const vadSuffix =
      record.latencyMetrics?.vadSavedPercent !== undefined &&
      record.latencyMetrics.vadSavedPercent > 0
        ? `（本地 VAD 靜音節省 ${record.latencyMetrics.vadSavedPercent}% 音訊）`
        : '';
    lines.push(
      `- 轉錄模式：${getTranscriptionModeLabel(record.transcriptionMode)}${vadSuffix}`
    );
  }

  if (record.latencyMetrics?.stopToCompleteMs !== undefined) {
    lines.push(
      `- 極速輸出耗時：${(record.latencyMetrics.stopToCompleteMs / 1000).toFixed(1)} 秒`
    );
  }

  if (record.estimatedCostUsd !== undefined && record.estimatedCostUsd > 0) {
    lines.push(`- 本次預估費用：${formatUsd(record.estimatedCostUsd, 'full')} USD`);
  }

  lines.push('', '---', '');

  if (record.summaryMarkdown) {
    lines.push('## AI 結構化總結', '', record.summaryMarkdown, '', '---', '');
  }

  lines.push(`## 雙語逐字稿（原文 + ${record.targetLanguage}）`, '');
  for (const seg of record.segments) {
    if (seg.audioRetryPending) continue;
    lines.push(`**[${seg.formattedTime}]** ${seg.verbatimText}`);
    if (seg.translatedText) {
      lines.push(`> ${seg.translatedText}`);
    }
    lines.push('');
  }

  if (record.chatMessages.length > 0) {
    lines.push('---', '', '## AI 追問紀錄', '');
    for (const msg of record.chatMessages) {
      const speaker = msg.role === 'user' ? '**提問**' : '**Gemini**';
      lines.push(`${speaker}：${msg.content}`, '');
    }
  }

  return lines.join('\n').trim() + '\n';
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(area);
    return ok;
  }
}

export async function shareOrCopyReport(
  record: RecordingSessionRecord
): Promise<'shared' | 'cancelled' | 'copied' | 'failed'> {
  const markdown = buildMarkdownReport(record);
  if (typeof navigator.share === 'function') {
    try {
      await navigator.share({
        title: record.title,
        text: markdown,
      });
      return 'shared';
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        return 'cancelled';
      }
    }
  }
  const copied = await copyTextToClipboard(markdown);
  return copied ? 'copied' : 'failed';
}

export function downloadMarkdownFile(record: RecordingSessionRecord): void {
  const markdown = buildMarkdownReport(record);
  const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeName = record.title.replace(/[\\/:*?"<>|]/g, '_').slice(0, 48) || 'flashnote';
  a.href = url;
  a.download = `${safeName}.md`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}
