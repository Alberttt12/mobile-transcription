export type RecorderPhase =
  | 'IDLE'
  | 'CONNECTING'
  | 'RECORDING'
  | 'PAUSED'
  | 'FINALIZING'
  | 'COMPLETED';

export type TranscriptViewMode = 'bilingual' | 'translation' | 'verbatim';

export type TargetLanguage = '繁體中文' | 'English' | '日本語' | '한국어';

export type InputLanguageMode =
  | 'en-US'
  | 'zh-TW'
  | 'zh-en'
  | 'ja-JP'
  | 'de-DE'
  | 'fr-FR'
  | 'en-de'
  | 'auto';

export function isValidInputLanguageMode(
  value: unknown
): value is InputLanguageMode {
  return (
    value === 'en-US' ||
    value === 'zh-TW' ||
    value === 'zh-en' ||
    value === 'ja-JP' ||
    value === 'de-DE' ||
    value === 'fr-FR' ||
    value === 'en-de' ||
    value === 'auto'
  );
}

export type TranscriptionMode = 'live' | 'eco';

export interface TranscriptSegment {
  id: string;
  timestampMs: number;
  formattedTime: string; // [MM:SS]
  verbatimText: string;
  translatedText: string;
  translationStatus: 'pending' | 'retrying' | 'done' | 'error';
  translationError?: string;
  retryInfo?: string;
  detectedLanguage?: string;
  audioRetryPending?: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  createdAt: number;
  isError?: boolean;
}

export interface LatencyMetrics {
  stopToTranscriptMs?: number;
  stopToCompleteMs?: number;
  vadSavedPercent?: number;
}

export interface RecordingSessionRecord {
  id: string;
  title: string;
  customTitle?: string;
  createdAt: number;
  durationMs: number;
  inputLanguage?: InputLanguageMode;
  transcriptionMode?: TranscriptionMode;
  targetLanguage: TargetLanguage;
  segments: TranscriptSegment[];
  summaryMarkdown: string;
  chatMessages: ChatMessage[];
  latencyMetrics?: LatencyMetrics;
  estimatedCostUsd?: number;
}

export type ApiRateTier = 'auto' | 'paid';

export type AudioCaptureProfile = 'standard' | 'broadcast';

export function isValidAudioCaptureProfile(
  value: unknown
): value is AudioCaptureProfile {
  return value === 'standard' || value === 'broadcast';
}

export interface AppSettings {
  apiKey: string;
  inputLanguage: InputLanguageMode;
  targetLanguage: TargetLanguage;
  customVocabulary: string; // comma-separated domain terms
  transcriptionMode: TranscriptionMode;
  vadEnabled: boolean;
  apiRateTier?: ApiRateTier;
  audioCaptureProfile?: AudioCaptureProfile;
}

export function resolveBcp47LanguageCodes(mode: InputLanguageMode): string[] {
  switch (mode) {
    case 'en-US':
      return ['en-US'];
    case 'zh-TW':
      return ['cmn-Hant-TW'];
    case 'zh-en':
      return ['cmn-Hant-TW', 'en-US'];
    case 'ja-JP':
      return ['ja-JP'];
    case 'de-DE':
      return ['de-DE'];
    case 'fr-FR':
      return ['fr-FR'];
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
    case 'zh-TW':
      return '中文 (ZH)';
    case 'zh-en':
      return '中＋英';
    case 'ja-JP':
      return '日文 (JA)';
    case 'de-DE':
      return '德文 (DE)';
    case 'fr-FR':
      return '法文 (FR)';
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
