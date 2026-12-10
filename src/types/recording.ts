export type RecorderPhase =
  | 'IDLE'
  | 'CONNECTING'
  | 'RECORDING'
  | 'FINALIZING'
  | 'COMPLETED';

export type TranscriptViewMode = 'bilingual' | 'translation' | 'verbatim';

export type SummaryTemplate = 'meeting' | 'lecture' | 'memo';

export type TargetLanguage = '繁體中文' | 'English' | '日本語' | '한국어';

export type InputLanguageMode = 'en-US' | 'de-DE' | 'en-de' | 'auto';

export type TranscriptionMode = 'live' | 'eco';

export interface TranscriptSegment {
  id: string;
  timestampMs: number;
  formattedTime: string; // [MM:SS]
  verbatimText: string;
  translatedText: string;
  translationStatus: 'pending' | 'done' | 'error';
  detectedLanguage?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
}

export interface LatencyMetrics {
  stopToTranscriptMs?: number;
  stopToCompleteMs?: number;
  vadSavedPercent?: number;
}

export interface RecordingSessionRecord {
  id: string;
  title: string;
  createdAt: number;
  durationMs: number;
  inputLanguage?: InputLanguageMode;
  transcriptionMode?: TranscriptionMode;
  targetLanguage: TargetLanguage;
  summaryTemplate: SummaryTemplate;
  segments: TranscriptSegment[];
  summaryMarkdown: string;
  chatMessages: ChatMessage[];
  latencyMetrics?: LatencyMetrics;
}

export interface AppSettings {
  apiKey: string;
  inputLanguage: InputLanguageMode;
  targetLanguage: TargetLanguage;
  defaultTemplate: SummaryTemplate;
  customVocabulary: string; // comma-separated domain terms
  transcriptionMode: TranscriptionMode;
  vadEnabled: boolean;
}

export function resolveBcp47LanguageCodes(mode: InputLanguageMode): string[] {
  switch (mode) {
    case 'en-US':
      return ['en-US'];
    case 'de-DE':
      return ['de-DE'];
    case 'en-de':
      return ['en-US', 'de-DE'];
    case 'auto':
    default:
      return [];
  }
}

export function getInputLanguageLabel(mode: InputLanguageMode): string {
  switch (mode) {
    case 'en-US':
      return '英文 (EN)';
    case 'de-DE':
      return '德文 (DE)';
    case 'en-de':
      return '英＋德';
    case 'auto':
    default:
      return '自動偵測';
  }
}

export function getTranscriptionModeLabel(mode: TranscriptionMode): string {
  return mode === 'eco' ? '超省額度' : '極速逐字';
}
