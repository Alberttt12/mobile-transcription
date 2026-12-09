export type RecorderPhase =
  | 'IDLE'
  | 'CONNECTING'
  | 'RECORDING'
  | 'FINALIZING'
  | 'COMPLETED';

export type TranscriptViewMode = 'bilingual' | 'translation' | 'verbatim';

export type SummaryTemplate = 'meeting' | 'lecture' | 'memo';

export type TargetLanguage = '繁體中文' | 'English' | '日本語' | '한국어';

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
}

export interface RecordingSessionRecord {
  id: string;
  title: string;
  createdAt: number;
  durationMs: number;
  targetLanguage: TargetLanguage;
  summaryTemplate: SummaryTemplate;
  segments: TranscriptSegment[];
  summaryMarkdown: string;
  chatMessages: ChatMessage[];
  latencyMetrics?: LatencyMetrics;
}

export interface AppSettings {
  apiKey: string;
  targetLanguage: TargetLanguage;
  defaultTemplate: SummaryTemplate;
  customVocabulary: string; // comma-separated domain terms
}
