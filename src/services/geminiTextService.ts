import {
  AudioTranscriptionConfigMode,
  type GoogleGenAI,
  ThinkingLevel,
} from '@google/genai';
import {
  BATCH_TRANSCRIBE_MODEL,
  FAST_TEXT_MODEL,
  SUMMARY_AND_QA_MODEL,
  getCachedGeminiClient,
  resolveFastThinkingLevel,
  supportsMinimalThinking,
} from '../config/geminiConfig';
import type {
  ChatMessage,
  InputLanguageMode,
  TargetLanguage,
  TranscriptSegment,
} from '../types/recording';
import { resolveBcp47LanguageCodes } from '../types/recording';
import type { ApiTokenUsageDelta, TrackedModelId } from '../types/usage';
import {
  logApiResponse,
  logRetryEvent,
  recordApiRequestTimestamp,
} from './debugLogger';
import { extractGenerateContentUsage, usageMonitor } from './usageMonitor';

export { BATCH_TRANSCRIBE_MODEL, FAST_TEXT_MODEL, SUMMARY_AND_QA_MODEL };

export type GenAIClientFactory = (apiKey: string) => GoogleGenAI;

function getRawUsageMetadata(responseOrChunk: unknown): unknown {
  if (!responseOrChunk || typeof responseOrChunk !== 'object') return undefined;
  const obj = responseOrChunk as Record<string, unknown>;
  return obj['usageMetadata'] ?? obj['usage_metadata'];
}

function reportUsageMetadata(
  model: TrackedModelId,
  rawUsage: unknown,
  onUsage?: (delta: ApiTokenUsageDelta) => void
): void {
  const parsed = extractGenerateContentUsage(rawUsage);
  if (!parsed) return;
  const delta: ApiTokenUsageDelta = {
    model,
    inputTokens: parsed.inputTokens,
    outputTokens: parsed.outputTokens,
    requestDelta: 1,
  };
  if (onUsage) {
    onUsage(delta);
  } else {
    usageMonitor.recordUsage(delta);
  }
}

export function isTransientError(err: unknown): boolean {
  const e = err as {
    status?: unknown;
    code?: unknown;
    name?: unknown;
    message?: unknown;
    error?: { code?: unknown; status?: unknown; message?: unknown };
  };
  const rawCode = e?.status ?? e?.code ?? e?.error?.code;
  const code =
    rawCode !== undefined && rawCode !== null && rawCode !== ''
      ? Number(rawCode)
      : NaN;

  if ([400, 401, 403, 404].includes(code)) {
    return false;
  }

  const msg =
    [
      e?.message,
      e?.error?.message,
      e?.error?.status,
      typeof err === 'string' ? err : '',
    ]
      .filter((v): v is string => typeof v === 'string' && v.length > 0)
      .join(' ') || String(err ?? '');

  if (/API_KEY_INVALID|PERMISSION_DENIED|INVALID_ARGUMENT/i.test(msg)) {
    return false;
  }

  if ([408, 429, 500, 502, 503, 504].includes(code)) {
    return true;
  }

  if (e?.name === 'AbortError' || e?.name === 'TimeoutError') {
    return true;
  }

  return /\b(408|429|500|502|503|504)\b|UNAVAILABLE|RESOURCE_EXHAUSTED|INTERNAL|DEADLINE_EXCEEDED|high demand|overloaded|rate limit|too many requests|temporarily|try again|failed to fetch|load failed|networkerror|network request failed|fetch failed|timed?\s*out|econnreset|etimedout|socket hang up|connection reset/i.test(
    msg
  );
}

export function formatTranslationErrorHint(err: unknown): string {
  const e = err as {
    status?: unknown;
    code?: unknown;
    name?: unknown;
    message?: unknown;
    error?: { code?: unknown; message?: unknown };
  };
  const rawCode = e?.status ?? e?.code ?? e?.error?.code;
  const code =
    rawCode !== undefined && rawCode !== null && rawCode !== ''
      ? Number(rawCode)
      : NaN;
  const rawMsg =
    [e?.message, e?.error?.message, typeof err === 'string' ? err : '']
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .join(' ') || String(err ?? '');

  if (
    code === 429 ||
    /\b429\b|RESOURCE_EXHAUSTED|rate limit|too many requests/i.test(rawMsg)
  ) {
    return 'API 請求過於頻繁 (429)';
  }
  if (
    code === 503 ||
    /\b503\b|UNAVAILABLE|overloaded|high demand/i.test(rawMsg)
  ) {
    return '模型暫時忙碌 (503)';
  }
  if (
    code === 401 ||
    code === 403 ||
    /\b(401|403)\b|API_KEY_INVALID|PERMISSION_DENIED/i.test(rawMsg)
  ) {
    return 'API Key 無效或無權限';
  }
  if (
    e?.name === 'AbortError' ||
    e?.name === 'TimeoutError' ||
    /timed?\s*out|timeout/i.test(rawMsg)
  ) {
    return '翻譯連線逾時';
  }
  if (
    /failed to fetch|load failed|networkerror|network request failed|fetch failed|network/i.test(
      rawMsg
    )
  ) {
    return '網路連線不穩定';
  }
  if (/無法產出有效譯文/.test(rawMsg)) {
    return '未能產出目標語言譯文';
  }

  const cleanMsg = rawMsg.replace(/\s+/g, ' ').trim();
  if (!cleanMsg || cleanMsg === '[object Object]') {
    return '翻譯請求失敗';
  }
  return cleanMsg.length > 48 ? `${cleanMsg.slice(0, 48)}…` : cleanMsg;
}

function createAbortError(): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException('Aborted', 'AbortError');
  }
  const err = new Error('Aborted');
  err.name = 'AbortError';
  return err;
}

function createTimeoutError(message: string): Error {
  const err = new Error(message);
  err.name = 'TimeoutError';
  return err;
}

function waitWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(createAbortError());
  }
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function raceWithTimeoutAndAbort<T>(
  promise: Promise<T>,
  timeoutMs: number,
  label: string,
  signal?: AbortSignal
): Promise<T> {
  if (signal?.aborted) {
    promise.catch(() => {});
    throw createAbortError();
  }
  if ((timeoutMs <= 0 || !Number.isFinite(timeoutMs)) && !signal) {
    return promise;
  }
  promise.catch(() => {});

  return new Promise<T>((resolve, reject) => {
    let settled = false;
    let timerId: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timerId !== undefined) {
        clearTimeout(timerId);
        timerId = undefined;
      }
      signal?.removeEventListener('abort', onAbort);
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(createAbortError());
    };

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
      timerId = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(createTimeoutError(`${label} timed out after ${timeoutMs}ms`));
      }, timeoutMs);
    }

    promise.then(
      (value) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(value);
      },
      (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      }
    );
  });
}

type GenerateContentReq = Parameters<GoogleGenAI['models']['generateContent']>[0];
type GenerateContentRes = Awaited<ReturnType<GoogleGenAI['models']['generateContent']>>;

export interface RetryEventInfo {
  attempt: number;
  maxAttempts: number;
  waitMs: number;
  statusCode?: number;
  isRateLimited: boolean;
  model: TrackedModelId;
  reason: string;
}

export function extractHttpStatus(err: unknown): number | undefined {
  const e = err as {
    status?: unknown;
    code?: unknown;
    error?: { code?: unknown };
  };
  const rawCode = e?.status ?? e?.code ?? e?.error?.code;
  const code =
    rawCode !== undefined && rawCode !== null && rawCode !== ''
      ? Number(rawCode)
      : NaN;
  if (Number.isFinite(code) && code >= 100 && code <= 599) {
    return code;
  }
  const msg =
    typeof (err as { message?: unknown })?.message === 'string'
      ? (err as { message: string }).message
      : typeof err === 'string'
      ? err
      : '';
  const match = msg.match(/\b(400|401|403|404|408|429|500|502|503|504)\b/);
  return match ? Number(match[1]) : undefined;
}

export function isRateLimitError(err: unknown): boolean {
  const status = extractHttpStatus(err);
  if (status === 429) return true;
  const e = err as {
    message?: unknown;
    error?: { status?: unknown; message?: unknown };
  };
  const msg =
    [
      e?.message,
      e?.error?.message,
      e?.error?.status,
      typeof err === 'string' ? err : '',
    ]
      .filter((v): v is string => typeof v === 'string' && v.length > 0)
      .join(' ') || String(err ?? '');
  return /\b429\b|RESOURCE_EXHAUSTED|rate limit|too many requests/i.test(msg);
}

export function extractRetryAfterMs(err: unknown): number | undefined {
  const e = err as {
    retryAfterMs?: unknown;
    headers?: { get?: (name: string) => string | null } | Record<string, unknown>;
    message?: unknown;
    error?: { message?: unknown };
  };
  if (typeof e?.retryAfterMs === 'number' && Number.isFinite(e.retryAfterMs)) {
    return Math.min(30_000, Math.max(500, Math.round(e.retryAfterMs)));
  }

  let headerVal: string | null | undefined;
  if (e?.headers && typeof e.headers === 'object') {
    if (typeof (e.headers as { get?: unknown }).get === 'function') {
      headerVal = (e.headers as { get: (name: string) => string | null }).get(
        'retry-after'
      );
    } else {
      const rec = e.headers as Record<string, unknown>;
      const raw = rec['retry-after'] ?? rec['Retry-After'];
      if (typeof raw === 'string' || typeof raw === 'number') {
        headerVal = String(raw);
      }
    }
  }
  if (headerVal) {
    const secs = Number(headerVal.trim());
    if (Number.isFinite(secs) && secs > 0) {
      return Math.min(30_000, Math.max(500, Math.round(secs * 1000)));
    }
  }

  const msg = [e?.message, e?.error?.message]
    .filter((v): v is string => typeof v === 'string' && v.length > 0)
    .join(' ');
  const secMatch = msg.match(/retry(?:\s+in|\s+after)?\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?/i);
  if (secMatch) {
    const secs = Number(secMatch[1]);
    if (Number.isFinite(secs) && secs > 0) {
      return Math.min(30_000, Math.max(500, Math.round(secs * 1000)));
    }
  }
  return undefined;
}

async function generateContentWithRetry(params: {
  ai: GoogleGenAI;
  contents: GenerateContentReq['contents'];
  baseConfig?: GenerateContentReq['config'];
  attempts: ReadonlyArray<{ model: TrackedModelId; thinkingLevel?: ThinkingLevel }>;
  timeoutMs: number;
  retryBaseDelayMs?: number;
  hasExplicitRetryDelay?: boolean;
  op?: string;
  inputChars?: number;
  signal?: AbortSignal;
  onApiRequest?: () => void;
  onRetry?: (info: RetryEventInfo) => void;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<{ response: GenerateContentRes; model: TrackedModelId }> {
  const {
    ai,
    contents,
    baseConfig,
    attempts,
    timeoutMs,
    retryBaseDelayMs = 1000,
    hasExplicitRetryDelay = false,
    op = 'generateContent',
    inputChars,
    signal,
    onApiRequest,
    onRetry,
    onUsage,
  } = params;

  let lastErr: unknown;
  for (let i = 0; i < attempts.length; i++) {
    if (signal?.aborted) {
      throw createAbortError();
    }

    const attempt = attempts[i];
    const config: GenerateContentReq['config'] =
      attempt.thinkingLevel !== undefined || baseConfig !== undefined || signal
        ? {
            ...(baseConfig ?? {}),
            ...(attempt.thinkingLevel !== undefined
              ? { thinkingConfig: { thinkingLevel: attempt.thinkingLevel } }
              : {}),
            ...(signal ? { abortSignal: signal } : {}),
          }
        : undefined;

    const rpm = recordApiRequestTimestamp();
    onApiRequest?.();
    const t0 = Date.now();
    try {
      const response = await raceWithTimeoutAndAbort(
        ai.models.generateContent({
          model: attempt.model,
          contents,
          ...(config !== undefined ? { config } : {}),
        }),
        timeoutMs,
        attempt.model,
        signal
      );
      logApiResponse({
        model: attempt.model,
        op,
        status: 200,
        rpm,
        latencyMs: Date.now() - t0,
        chars: inputChars,
      });
      reportUsageMetadata(attempt.model, getRawUsageMetadata(response), onUsage);
      return { response, model: attempt.model };
    } catch (err) {
      if (signal?.aborted) {
        throw createAbortError();
      }
      lastErr = err;
      const statusCode = extractHttpStatus(err);
      const rateLimited = isRateLimitError(err);
      logApiResponse({
        model: attempt.model,
        op,
        status: statusCode ?? 'ERR',
        rpm,
        latencyMs: Date.now() - t0,
        chars: inputChars,
        rateLimited,
      });

      if (!isTransientError(err) || i === attempts.length - 1) {
        throw err;
      }

      let waitMs: number;
      if (hasExplicitRetryDelay) {
        waitMs =
          retryBaseDelayMs > 0
            ? Math.round(
                retryBaseDelayMs * 2 ** Math.min(i, 3) +
                  Math.random() * Math.min(120, retryBaseDelayMs * 10)
              )
            : 0;
      } else if (rateLimited) {
        const computed = Math.min(30_000, 3000 * 2 ** Math.min(i, 3));
        const retryAfter = extractRetryAfterMs(err);
        waitMs = Math.min(
          30_000,
          Math.max(computed, retryAfter ?? 0) + Math.round(Math.random() * 400)
        );
      } else {
        waitMs = Math.min(
          15_000,
          1000 * 2 ** Math.min(i, 3) + Math.round(Math.random() * 250)
        );
      }

      const reason = formatTranslationErrorHint(err);
      logRetryEvent({
        model: attempt.model,
        op,
        attempt: i + 1,
        maxAttempts: attempts.length - 1,
        waitMs,
        status: statusCode,
        isRateLimited: rateLimited,
        reason,
      });
      onRetry?.({
        attempt: i + 1,
        maxAttempts: attempts.length - 1,
        waitMs,
        statusCode,
        isRateLimited: rateLimited,
        model: attempt.model,
        reason,
      });

      if (waitMs > 0) {
        await waitWithAbort(waitMs, signal);
      }
    }
  }
  throw lastErr;
}

function describeSourceLanguageHint(mode?: InputLanguageMode): string {
  switch (mode) {
    case 'en-US':
      return '英文 (English)';
    case 'zh-TW':
      return '繁體中文 (Traditional Chinese)';
    case 'zh-en':
      return '中文與英文雙語 (Chinese / English)';
    case 'ja-JP':
      return '日文 (日本語)';
    case 'de-DE':
      return '德文 (Deutsch)';
    case 'fr-FR':
      return '法文 (Français)';
    case 'en-de':
      return '英文與德文雙語 (English / Deutsch)';
    default:
      return '';
  }
}

/**
 * Verifies that a user-entered Gemini API key is valid with a bounded timeout.
 */
export async function verifyGeminiApiKey(
  apiKey: string,
  options?: {
    clientFactory?: GenAIClientFactory;
    onUsage?: (delta: ApiTokenUsageDelta) => void;
    timeoutMs?: number;
    signal?: AbortSignal;
  }
): Promise<void> {
  const trimmed = apiKey.trim();
  if (!trimmed) {
    throw new Error('請先輸入 Gemini API Key。');
  }
  const ai = (options?.clientFactory ?? getCachedGeminiClient)(trimmed);
  const timeoutMs = options?.timeoutMs ?? 10_000;
  const thinkingLevel = resolveFastThinkingLevel(FAST_TEXT_MODEL);
  const maxOutputTokens = supportsMinimalThinking(FAST_TEXT_MODEL) ? 16 : 64;

  const response = await raceWithTimeoutAndAbort(
    ai.models.generateContent({
      model: FAST_TEXT_MODEL,
      contents: 'Reply OK',
      config: {
        maxOutputTokens,
        thinkingConfig: {
          thinkingLevel,
        },
        ...(options?.signal ? { abortSignal: options.signal } : {}),
      },
    }),
    timeoutMs,
    FAST_TEXT_MODEL,
    options?.signal
  );
  reportUsageMetadata(
    FAST_TEXT_MODEL,
    getRawUsageMetadata(response),
    options?.onUsage
  );
}

/**
 * Safety-net fallback: if the user recorded a very short voice clip (<2s) or experienced
 * a WebSocket hiccup so Live streaming emitted 0 segments despite audible mic energy,
 * extracts the exact verbatim transcript directly from the in-memory WAV buffer in ~1s.
 */
export async function transcribeWavFallbackFast(params: {
  apiKey: string;
  wavBase64: string;
  mimeType?: string;
  inputLanguage?: InputLanguageMode;
  customVocabulary?: string;
  retryBaseDelayMs?: number;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  onRetry?: (info: RetryEventInfo) => void;
  onApiRequest?: () => void;
  signal?: AbortSignal;
  retryDelayMs?: number;
  timeoutMs?: number;
}): Promise<string> {
  const {
    apiKey,
    wavBase64,
    mimeType = 'audio/wav',
    inputLanguage,
    customVocabulary,
    retryBaseDelayMs,
    clientFactory = getCachedGeminiClient,
    onUsage,
    onRetry,
    onApiRequest,
    signal,
    retryDelayMs,
    timeoutMs = 20_000,
  } = params;
  const hasExplicitRetryDelay =
    retryDelayMs !== undefined || retryBaseDelayMs !== undefined;
  const effectiveRetryDelayMs = retryDelayMs ?? retryBaseDelayMs ?? 1000;
  const ai = clientFactory(apiKey);
  const languageCodes = inputLanguage ? resolveBcp47LanguageCodes(inputLanguage) : [];
  const vocabTerms = parseCustomVocabularyTerms(customVocabulary);

  const { response } = await generateContentWithRetry({
    ai,
    contents: [{ inlineData: { mimeType, data: wavBase64 } }],
    baseConfig: {
      audioTranscriptionConfig: {
        mode: AudioTranscriptionConfigMode.VERBATIM,
        ...(languageCodes.length ? { languageCodes } : {}),
        ...(vocabTerms.length ? { customVocabulary: vocabTerms } : {}),
      },
    },
    attempts: [
      { model: BATCH_TRANSCRIBE_MODEL },
      { model: BATCH_TRANSCRIBE_MODEL },
      { model: BATCH_TRANSCRIBE_MODEL },
    ],
    timeoutMs,
    retryBaseDelayMs: effectiveRetryDelayMs,
    hasExplicitRetryDelay,
    op: 'wavFallback',
    inputChars: wavBase64.length,
    signal,
    onApiRequest,
    onRetry,
    onUsage,
  });

  return extractAudioTranscriptionText(response);
}

export interface ContextPair {
  verbatim: string;
  translated?: string;
}

const NON_SPEECH_HALLUCINATION_RE =
  /^(?:\[(?:silence|noise|inaudible|music|applause|laughter|靜音|無聲|雜音|音樂)\]|\((?:silence|noise|inaudible|music|applause|laughter|靜音|無聲|雜音|音樂)\)|\.{2,}|…+)$/i;

function isNonSpeechHallucination(text: string): boolean {
  return NON_SPEECH_HALLUCINATION_RE.test(text.trim());
}

function formatRecentContextLines(
  recentContext?: string[],
  recentPairs?: ContextPair[]
): string {
  if (recentPairs && recentPairs.length > 0) {
    return recentPairs
      .filter((p) => p.verbatim.trim().length > 0)
      .slice(-4)
      .map((p, idx) => {
        const trans = p.translated?.trim();
        return trans
          ? `${idx + 1}. 原文：${p.verbatim.trim()} => 譯文：${trans}`
          : `${idx + 1}. 原文：${p.verbatim.trim()}`;
      })
      .join('\n');
  }
  if (recentContext && recentContext.length > 0) {
    return recentContext
      .filter((c) => c.trim().length > 0)
      .slice(-4)
      .map((c, idx) => `${idx + 1}. ${c.trim()}`)
      .join('\n');
  }
  return '';
}

export function parseCustomVocabularyTerms(raw?: string, maxTerms = 1000): string[] {
  const seen = new Set<string>();
  const terms: string[] = [];
  for (const part of (raw ?? '').split(/[,，;；\n]/)) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    terms.push(trimmed);
    if (terms.length >= maxTerms) break;
  }
  return terms;
}

/**
 * Deduplicates and caps custom vocabulary terms for text systemInstruction prompts
 * so massive STT dictionaries do not inflate per-utterance prompt token spend.
 */
export function formatCustomVocabularyForPrompt(
  raw?: string,
  maxTerms = 250
): string {
  return parseCustomVocabularyTerms(raw, maxTerms).join(', ');
}

export function extractAudioTranscriptionText(response: unknown): string {
  const r = response as {
    text?: string;
    candidates?: Array<{ content?: { parts?: Array<Record<string, any>> } }>;
  };
  const parts = r?.candidates?.[0]?.content?.parts ?? [];
  const texts: string[] = [];
  for (const part of parts) {
    const candidates = [part?.audioTranscription?.text, part?.audio_transcription?.text, part?.text];
    const hit = candidates.find((c) => typeof c === 'string' && c.trim());
    if (hit) texts.push((hit as string).trim());
  }
  if (texts.length) return texts.join(' ');
  return (r?.text ?? '').trim();
}

export interface EcoUtteranceResult {
  verbatimText: string;
  translatedText: string;
  detectedLanguage?: string;
  translationFailed?: boolean;
}

const HAN_REGEX = /[\u4e00-\u9fff]/g;
const LATIN_REGEX = /[A-Za-zÀ-ÖØ-öø-ÿ]/g;
const LATIN_WORD_REGEX = /[A-Za-zÀ-ÖØ-öø-ÿ]+/g;
const KANA_REGEX = /[\u3040-\u30ff]/g;
const HANGUL_REGEX = /[\uac00-\ud7af]/g;
const GERMAN_STOPWORD_REGEX =
  /\b(?:und|der|die|das|nicht|ist|wir|sie|ein|eine|mit|für|auf|von|zu|den|dem|des|ich|haben|werden|sind)\b/i;

function countMatches(str: string, regex: RegExp): number {
  return (str.match(regex) ?? []).length;
}

function isLowercaseLatinWord(word: string): boolean {
  return /^[a-zà-öø-ÿ]{2,}$/.test(word);
}

function isAllCapsAcronym(word: string): boolean {
  return /^[A-Z]{2,}$/.test(word);
}

function isShortProperNounSequence(text: string): boolean {
  if (countMatches(text, HAN_REGEX) > 0) return false;
  const latinWords = text.match(LATIN_WORD_REGEX) ?? [];
  return (
    latinWords.length >= 1 &&
    latinWords.length <= 4 &&
    latinWords.every((w) => !isLowercaseLatinWord(w))
  );
}

function normalizeForCompare(str: string): string {
  return str.toLowerCase().replace(/[\s\p{P}]+/gu, '');
}

/**
 * Detects whether a translation output is empty or merely echoed the foreign source text
 * (for example, returning German words in the 繁體中文 slot on long utterances).
 */
export function needsTranslationRepair(
  verbatimText: string,
  translatedText: string,
  targetLanguage: TargetLanguage,
  inputLanguage?: InputLanguageMode
): boolean {
  if (!verbatimText.trim()) return false;
  if (!translatedText.trim()) return true;

  const srcHan = countMatches(verbatimText, HAN_REGEX);
  const srcLatin = countMatches(verbatimText, LATIN_REGEX);
  const srcLatinWords = verbatimText.match(LATIN_WORD_REGEX) ?? [];
  const srcLowercaseLatinWords = srcLatinWords.filter(isLowercaseLatinWord);
  const wordCount = verbatimText.trim().split(/\s+/).filter(Boolean).length;

  if (targetLanguage === '繁體中文') {
    const transHan = countMatches(translatedText, HAN_REGEX);
    const transLatinWords = translatedText.match(LATIN_WORD_REGEX) ?? [];
    const srcKana = countMatches(verbatimText, KANA_REGEX);
    const transKana = countMatches(translatedText, KANA_REGEX);
    const isExactEcho =
      normalizeForCompare(translatedText) === normalizeForCompare(verbatimText);
    if (
      (srcKana >= 2 && isExactEcho) ||
      (srcKana >= 4 &&
        ((transKana >= Math.ceil(srcKana * 0.6) && isExactEcho) ||
          (transHan === 0 && transKana >= 3)))
    ) {
      return true;
    }
    const srcHangul = countMatches(verbatimText, HANGUL_REGEX);
    const transHangul = countMatches(translatedText, HANGUL_REGEX);
    if (srcHangul >= 3 && transHangul >= 2) {
      return true;
    }

    // Already-Chinese code-switched utterances (e.g. "我們用 TypeScript 跟 Kubernetes 部署")
    if (
      srcHan >= 2 &&
      srcLowercaseLatinWords.length <= 2 &&
      srcHan >= srcLowercaseLatinWords.length * 2
    ) {
      return transHan === 0;
    }

    // Pure all-caps acronym/code phrases (e.g. "API SDK", "OKR KPI")
    if (
      srcHan === 0 &&
      srcLatinWords.length > 0 &&
      srcLatinWords.every(isAllCapsAcronym)
    ) {
      return false;
    }

    const isForeignSource =
      (inputLanguage !== undefined &&
        inputLanguage !== 'auto' &&
        srcHan === 0 &&
        srcLatin >= 4) ||
      (srcLatin >= 6 &&
        srcLatinWords.length >= 2 &&
        srcHan < srcLatinWords.length);

    const trimmedWord = verbatimText.trim();
    const isShortCodeOrAcronym =
      wordCount <= 1 &&
      (/^[A-Z0-9._-]{1,8}$/.test(trimmedWord) || srcLatin <= 3);

    if (!isForeignSource || isShortCodeOrAcronym) {
      return false;
    }

    if (transHan === 0) return true;
    if (isExactEcho) {
      return true;
    }

    const srcWordSet = new Set(srcLatinWords.map((w) => w.toLowerCase()));
    const echoedWords = transLatinWords.filter((w) =>
      srcWordSet.has(w.toLowerCase())
    );
    const echoedLowercaseWords = echoedWords.filter(isLowercaseLatinWord);
    const echoedWordRatio =
      echoedWords.length / Math.max(1, srcLatinWords.length);
    const hasManyEchoedLowercaseWords =
      echoedLowercaseWords.length >= 4 &&
      transHan < echoedLowercaseWords.length * 1.5;
    const hasOverwhelmingForeignEcho =
      transLatinWords.length >= 5 &&
      echoedWordRatio >= 0.7 &&
      transHan / Math.max(1, transHan + transLatinWords.length) < 0.35;

    return hasManyEchoedLowercaseWords || hasOverwhelmingForeignEcho;
  }

  if (targetLanguage === '日本語') {
    if (
      srcHan === 0 &&
      srcLatinWords.length > 0 &&
      srcLatinWords.every(isAllCapsAcronym)
    ) {
      return false;
    }
    const srcKana = countMatches(verbatimText, KANA_REGEX);
    if (srcLatin >= 6 && srcKana === 0 && srcHan === 0 && wordCount >= 2) {
      const transKana = countMatches(translatedText, KANA_REGEX);
      const transHan = countMatches(translatedText, HAN_REGEX);
      return transKana + transHan === 0;
    }
    if (
      srcHan >= 4 &&
      srcKana === 0 &&
      normalizeForCompare(translatedText) === normalizeForCompare(verbatimText)
    ) {
      return true;
    }
    return false;
  }

  if (targetLanguage === '한국어') {
    if (
      srcHan === 0 &&
      srcLatinWords.length > 0 &&
      srcLatinWords.every(isAllCapsAcronym)
    ) {
      return false;
    }
    const srcHangul = countMatches(verbatimText, HANGUL_REGEX);
    if (srcLatin >= 6 && srcHangul === 0 && wordCount >= 2) {
      return countMatches(translatedText, HANGUL_REGEX) === 0;
    }
    if (
      srcHan >= 3 &&
      srcHangul === 0 &&
      countMatches(translatedText, HANGUL_REGEX) === 0
    ) {
      return true;
    }
    return false;
  }

  if (targetLanguage === 'English') {
    const srcCjk =
      srcHan +
      countMatches(verbatimText, KANA_REGEX) +
      countMatches(verbatimText, HANGUL_REGEX);
    if (srcCjk >= 4 && srcLatin === 0) {
      return countMatches(translatedText, LATIN_REGEX) === 0;
    }
    if (
      wordCount >= 3 &&
      normalizeForCompare(translatedText) === normalizeForCompare(verbatimText) &&
      (inputLanguage === 'de-DE' ||
        inputLanguage === 'fr-FR' ||
        /[äöüßÄÖÜéèêëàâçùûüîïôœæÉÈÊËÀÂÇÙÛÜÎÏÔŒÆ]/.test(verbatimText) ||
        (inputLanguage === 'en-de' && GERMAN_STOPWORD_REGEX.test(verbatimText)))
    ) {
      return true;
    }
    return false;
  }

  return false;
}

/**
 * Parses JSON output from Eco single-call Flash-Lite audio transcription + translation,
 * gracefully handling markdown code fences, truncated JSON on long sentences, and empty clips.
 * Never copies foreign source text into `translatedText` when translation is missing.
 */
export function parseEcoUtteranceJson(rawText: string): EcoUtteranceResult {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();

  if (!cleaned) {
    return { verbatimText: '', translatedText: '' };
  }

  try {
    const parsed = JSON.parse(cleaned) as {
      verbatim?: unknown;
      translation?: unknown;
      language?: unknown;
    };
    const verbatimText =
      typeof parsed.verbatim === 'string' ? parsed.verbatim.trim() : '';
    if (!verbatimText) {
      return { verbatimText: '', translatedText: '' };
    }
    const translatedText =
      typeof parsed.translation === 'string' ? parsed.translation.trim() : '';
    const detectedLanguage =
      typeof parsed.language === 'string' && parsed.language.trim()
        ? parsed.language.trim()
        : undefined;
    return {
      verbatimText,
      translatedText,
      ...(detectedLanguage ? { detectedLanguage } : {}),
    };
  } catch {
    const unescapeJsonString = (s: string): string => {
      try {
        return (JSON.parse(`"${s}"`) as string).trim();
      } catch {
        return s
          .replace(/\\u([0-9a-fA-F]{4})/g, (_, hex: string) =>
            String.fromCharCode(parseInt(hex, 16))
          )
          .replace(/\\(["\\/bfnrt])/g, (_, ch: string) => {
            switch (ch) {
              case 'n':
                return '\n';
              case 'r':
                return '\r';
              case 't':
                return '\t';
              case 'b':
                return '\b';
              case 'f':
                return '\f';
              default:
                return ch;
            }
          })
          .trim();
      }
    };

    const verbatimMatch = cleaned.match(/"verbatim"\s*:\s*"((?:[^"\\]|\\.)*)"/);
    if (verbatimMatch) {
      const verbatimText = unescapeJsonString(verbatimMatch[1]);
      if (!verbatimText) {
        return { verbatimText: '', translatedText: '' };
      }
      const translationMatch = cleaned.match(
        /"translation"\s*:\s*"((?:[^"\\]|\\.)*)"/
      );
      const translatedText = translationMatch
        ? unescapeJsonString(translationMatch[1])
        : '';
      const langMatch = cleaned.match(/"language"\s*:\s*"((?:[^"\\]|\\.)*)"/);
      const detectedLanguage = langMatch ? unescapeJsonString(langMatch[1]) : '';
      return {
        verbatimText,
        translatedText,
        ...(detectedLanguage ? { detectedLanguage } : {}),
      };
    }

    if (cleaned.startsWith('{')) {
      return { verbatimText: '', translatedText: '' };
    }

    return {
      verbatimText: cleaned,
      translatedText: '',
    };
  }
}

const CJK_CHAR_RE = /[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]/;
const EDGE_PUNCT_END_RE = /[\s,.;:!?'"()[\]{}，。、；：！？「」『』（）—\-…]+$/;
const EDGE_PUNCT_START_RE = /^[\s,.;:!?'"()[\]{}，。、；：！？「」『』（）—\-…]+/;
const LEADING_SEP_AFTER_CUT_RE = /^[\s,.;:!?，。、；：！？]+/;

/**
 * Deterministically removes duplicate words at the boundary when a hard-cut Eco segment
 * contains ~400ms of overlapping audio with the preceding segment.
 */
export function trimBoundaryOverlap(prevText: string, nextText: string): string {
  const prev = prevText.trim();
  const next = nextText.trim();
  if (!prev || !next) return next;

  const prevCore = prev.replace(EDGE_PUNCT_END_RE, '');
  const nextCore = next.replace(EDGE_PUNCT_START_RE, '');
  if (!prevCore || !nextCore) return next;

  const prevTailChar = prevCore[prevCore.length - 1];
  const nextHeadChar = nextCore[0];
  if (CJK_CHAR_RE.test(prevTailChar) && CJK_CHAR_RE.test(nextHeadChar)) {
    const maxChars = Math.min(6, prevCore.length, nextCore.length);
    for (let k = maxChars; k >= 2; k--) {
      if (prevCore.slice(-k) === nextCore.slice(0, k)) {
        return nextCore.slice(k).replace(LEADING_SEP_AFTER_CUT_RE, '').trim();
      }
    }
    return next;
  }

  const tokenRegex = /[\p{L}\p{N}']+/gu;
  const extractTokens = (text: string) => {
    const tokens: Array<{ norm: string; start: number; end: number }> = [];
    for (const match of text.matchAll(tokenRegex)) {
      if (match.index !== undefined) {
        tokens.push({
          norm: match[0].toLowerCase(),
          start: match.index,
          end: match.index + match[0].length,
        });
      }
    }
    return tokens;
  };

  const prevTokens = extractTokens(prev).slice(-4);
  const nextTokens = extractTokens(next).slice(0, 4);
  const maxWords = Math.min(4, prevTokens.length, nextTokens.length);

  for (let k = maxWords; k >= 1; k--) {
    if (k === 1 && nextTokens[0].norm.length < 2) {
      continue;
    }
    const prevSlice = prevTokens.slice(prevTokens.length - k);
    const nextSlice = nextTokens.slice(0, k);
    let allMatch = true;
    for (let i = 0; i < k; i++) {
      if (prevSlice[i].norm !== nextSlice[i].norm) {
        allMatch = false;
        break;
      }
    }
    if (allMatch) {
      const cutPos = nextTokens[k - 1].end;
      return next.slice(cutPos).replace(LEADING_SEP_AFTER_CUT_RE, '').trim();
    }
  }

  return next;
}

/**
 * Quota-Saver ("超省額度") single-call audio pipeline:
 * Sends a VAD-trimmed spoken utterance WAV to `FAST_TEXT_MODEL` (default: `gemini-3.5-flash-lite`, $0.30/1M audio input)
 * and extracts BOTH verbatim transcript and polished target-language translation in one pass,
 * with schema enforcement and automatic self-healing if a long sentence echoes source language.
 */
export async function transcribeAndTranslateWavEco(params: {
  apiKey: string;
  wavBase64: string;
  inputLanguage?: InputLanguageMode;
  targetLanguage: TargetLanguage;
  customVocabulary?: string;
  recentContext?: string[];
  recentPairs?: ContextPair[];
  overlapFromPrevious?: boolean;
  retryBaseDelayMs?: number;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  onRetry?: (info: RetryEventInfo) => void;
  onApiRequest?: () => void;
  signal?: AbortSignal;
  retryDelayMs?: number;
  timeoutMs?: number;
}): Promise<EcoUtteranceResult> {
  const {
    apiKey,
    wavBase64,
    inputLanguage,
    targetLanguage,
    customVocabulary,
    recentContext = [],
    recentPairs,
    overlapFromPrevious = false,
    retryBaseDelayMs,
    clientFactory,
    onUsage,
    onRetry,
    onApiRequest,
    signal,
    retryDelayMs,
    timeoutMs,
  } = params;
  const hasExplicitRetryDelay =
    retryDelayMs !== undefined || retryBaseDelayMs !== undefined;
  const effectiveRetryDelayMs = retryDelayMs ?? retryBaseDelayMs ?? 1000;

  const wavTimeoutMs = timeoutMs ?? 20_000;
  const ai = clientFactory
    ? clientFactory(apiKey)
    : getCachedGeminiClient(apiKey);
  const fastThinkingLevel = resolveFastThinkingLevel(FAST_TEXT_MODEL);
  const langHintStr = describeSourceLanguageHint(inputLanguage);
  const langHint = langHintStr ? `\n主要語音語言提示：${langHintStr}。` : '';
  const normalizedVocab = formatCustomVocabularyForPrompt(customVocabulary);
  const vocabHint = normalizedVocab
    ? `\n專有名詞詞庫提示：${normalizedVocab}。`
    : '';
  const formattedContext = formatRecentContextLines(recentContext, recentPairs);
  const overlapNote =
    overlapFromPrevious && formattedContext
      ? '\n注意：本段開頭可能包含約 0.4 秒與上一句尾端重疊的緩衝音訊，若重疊字詞已出現在上一句結尾請避免重複輸出，但切勿漏掉任何新字詞。'
      : '';
  const contextBlock = formattedContext
    ? `前文脈絡（僅供專有名詞、代名詞與語意連貫參考；請仍完整轉錄本段音訊實際聽到的所有內容）：\n${formattedContext}${overlapNote}`
    : '';

  const translationRule =
    targetLanguage === '繁體中文'
      ? '必須將整段話精準翻譯為自然通順的台灣慣用繁體中文（即使長句或只切到半句也要翻成繁體中文，嚴禁直接複製德文或英文原句當作譯文），自動濾除口語贅詞（如 um, uh, äh, ähm, 那個）並保留專業術語精確性。'
      : `Must translate the entire utterance completely into ${targetLanguage} (never copy the source language text into translation even on long or partial clauses), removing spoken filler words while preserving technical proper nouns.`;

  const systemInstruction = `請聽取這段語音，一次完成「原文逐字稿」與「${targetLanguage}翻譯」，並嚴格以 JSON 物件回覆：

規則：
1. "verbatim"：從頭到尾完整、忠實地轉錄音訊中聽到的每一個字詞（包含句首與句尾的短字、連接詞、冠詞、介系詞與輕聲收尾詞，切勿省略或截斷），保留說話者的原語言文字與專有名詞拼寫。僅當整段音訊完全只有背景雜音、呼吸聲、咳嗽或靜音而無任何可辨識人聲詞彙時，才回傳 {"verbatim": "", "translation": "", "language": ""}。
2. "translation"：${translationRule}${langHint}${vocabHint}`;

  const promptText = contextBlock
    ? `${contextBlock}\n請依指示轉錄並翻譯這段語音。`
    : '請依指示轉錄並翻譯這段語音。';

  let parsed: EcoUtteranceResult;
  try {
    const { response } = await generateContentWithRetry({
      ai,
      contents: [
        {
          inlineData: {
            mimeType: 'audio/wav',
            data: wavBase64,
          },
        },
        {
          text: promptText,
        },
      ],
      baseConfig: {
        systemInstruction,
        responseMimeType: 'application/json',
        responseJsonSchema: {
          type: 'object',
          properties: {
            verbatim: {
              type: 'string',
              description:
                'Exact verbatim transcript in the original spoken language; empty string if silence/noise only.',
            },
            translation: {
              type: 'string',
              description: `Complete natural translation strictly in ${targetLanguage}. Never echo or leave foreign source sentences untranslated.`,
            },
            language: {
              type: 'string',
              description: 'BCP-47 language code such as de-DE, en-US, or cmn-Hant-TW.',
            },
          },
          required: ['verbatim', 'translation', 'language'],
        },
      },
      attempts: [
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
      ],
      timeoutMs: wavTimeoutMs,
      retryBaseDelayMs: effectiveRetryDelayMs,
      hasExplicitRetryDelay,
      op: 'ecoWav',
      inputChars: wavBase64.length,
      signal,
      onApiRequest,
      onRetry,
      onUsage,
    });
    parsed = parseEcoUtteranceJson(response.text ?? '');
  } catch (err) {
    if (signal?.aborted) {
      throw createAbortError();
    }
    if (!isTransientError(err)) {
      throw err;
    }
    const fallbackVerbatim = await transcribeWavFallbackFast({
      apiKey,
      wavBase64,
      inputLanguage,
      customVocabulary,
      clientFactory,
      onUsage,
      onRetry,
      onApiRequest,
      signal,
      ...(hasExplicitRetryDelay ? { retryDelayMs: effectiveRetryDelayMs } : {}),
      timeoutMs: wavTimeoutMs,
    });
    if (!fallbackVerbatim || isNonSpeechHallucination(fallbackVerbatim)) {
      return { verbatimText: '', translatedText: '' };
    }
    try {
      const fallbackTranslated = await translateUtteranceFast({
        apiKey,
        verbatimText: fallbackVerbatim,
        inputLanguage,
        targetLanguage,
        customVocabulary,
        recentContext,
        recentPairs,
        clientFactory,
        onUsage,
        onRetry,
        onApiRequest,
        signal,
        ...(hasExplicitRetryDelay ? { retryDelayMs: effectiveRetryDelayMs } : {}),
        timeoutMs,
      });
      return {
        verbatimText: fallbackVerbatim,
        translatedText: fallbackTranslated,
      };
    } catch {
      if (signal?.aborted) {
        throw createAbortError();
      }
      return {
        verbatimText: fallbackVerbatim,
        translatedText: '',
        translationFailed: true,
      };
    }
  }

  if (!parsed.verbatimText || isNonSpeechHallucination(parsed.verbatimText)) {
    return { verbatimText: '', translatedText: '' };
  }

  if (
    needsTranslationRepair(
      parsed.verbatimText,
      parsed.translatedText,
      targetLanguage,
      inputLanguage
    )
  ) {
    try {
      const repaired = await translateUtteranceFast({
        apiKey,
        verbatimText: parsed.verbatimText,
        inputLanguage,
        targetLanguage,
        customVocabulary,
        recentContext,
        recentPairs,
        retryBaseDelayMs,
        clientFactory,
        onUsage,
        onRetry,
        onApiRequest,
        signal,
        retryDelayMs,
        timeoutMs,
      });
      if (
        repaired &&
        (!needsTranslationRepair(
          parsed.verbatimText,
          repaired,
          targetLanguage,
          inputLanguage
        ) ||
          (targetLanguage === '繁體中文' &&
            isShortProperNounSequence(parsed.verbatimText)))
      ) {
        return {
          ...parsed,
          translatedText: repaired,
        };
      }
    } catch {
      if (signal?.aborted) {
        throw createAbortError();
      }
      // Fall through to mark translationFailed so user can tap retry
    }
    return {
      ...parsed,
      translatedText: '',
      translationFailed: true,
    };
  }

  return parsed;
}

/**
 * Translates a single finalized utterance into polished TargetLanguage (default: 繁體中文)
 * while recording is still active, using preceding utterances for terminology consistency.
 * Retries transient errors (with model fallback) and escalates stubborn source-language echoes.
 */
export async function translateUtteranceFast(params: {
  apiKey: string;
  verbatimText: string;
  inputLanguage?: InputLanguageMode;
  targetLanguage: TargetLanguage;
  customVocabulary?: string;
  recentContext: string[];
  recentPairs?: ContextPair[];
  retryBaseDelayMs?: number;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  onRetry?: (info: RetryEventInfo) => void;
  onApiRequest?: () => void;
  signal?: AbortSignal;
  retryDelayMs?: number;
  timeoutMs?: number;
}): Promise<string> {
  const {
    apiKey,
    verbatimText,
    inputLanguage,
    targetLanguage,
    customVocabulary,
    recentContext,
    recentPairs,
    retryBaseDelayMs,
    clientFactory = getCachedGeminiClient,
    onUsage,
    onRetry,
    onApiRequest,
    signal,
    retryDelayMs,
    timeoutMs = 12_000,
  } = params;
  const hasExplicitRetryDelay =
    retryDelayMs !== undefined || retryBaseDelayMs !== undefined;
  const effectiveRetryDelayMs = retryDelayMs ?? retryBaseDelayMs ?? 1000;

  const trimmedSource = verbatimText.trim();
  if (!trimmedSource) {
    return '';
  }
  if (!/[\p{L}]/u.test(trimmedSource)) {
    return trimmedSource;
  }

  const ai = clientFactory(apiKey);
  const fastThinkingLevel = resolveFastThinkingLevel(FAST_TEXT_MODEL);

  const sourceHint = describeSourceLanguageHint(inputLanguage);
  const sourceClause = sourceHint ? `（來源語音主要為${sourceHint}）` : '';
  const normalizedVocab = formatCustomVocabularyForPrompt(customVocabulary);
  const vocabHint = normalizedVocab
    ? `\n\n專有名詞詞庫參考（請保留正確專有名詞拼寫或使用慣用譯法）：${normalizedVocab}`
    : '';

  const formattedContext = formatRecentContextLines(recentContext, recentPairs);
  const contextBlock = formattedContext
    ? `前文脈絡（僅供專有名詞與指代參考，請勿重複翻譯前文）：\n${formattedContext}\n\n`
    : '';

  const langInstruction =
    targetLanguage === '繁體中文'
      ? `請將下方「當前語音原句」${sourceClause}完整翻譯為自然、通順的台灣慣用繁體中文。即使原句很長、只講到半句、或僅為簡短語氣詞/猶豫詞（例如 um, uh, ähm, mhm），也必須輸出簡短自然的台灣繁體中文（如「嗯⋯」「好的」），切勿回傳空白字串，更嚴禁直接複製外語原文。若原句包含主體內容與口語贅詞（如 um, uh, äh, ähm, also）請自動濾除贅詞，並精準處理學術或專業術語。只輸出中文譯文，不要加任何解釋或引號。`
      : `Translate the "Current Utterance"${sourceClause} below completely and naturally into ${targetLanguage}, even if it is a long or incomplete clause. Never echo the source language untranslated and never return an empty string (even for brief filler words or backchannels, output a brief natural equivalent in ${targetLanguage}); remove spoken filler words when translating full phrases while preserving technical proper nouns. Output ONLY the ${targetLanguage} text with no quotes or explanation.`;

  const { response } = await generateContentWithRetry({
    ai,
    contents: `${contextBlock}當前語音原句：\n${trimmedSource}`,
    baseConfig: {
      systemInstruction: `${langInstruction}${vocabHint}`,
    },
    attempts: [
      { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
      { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
      { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
      { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
    ],
    timeoutMs,
    retryBaseDelayMs: effectiveRetryDelayMs,
    hasExplicitRetryDelay,
    op: 'translateSingle',
    inputChars: trimmedSource.length,
    signal,
    onApiRequest,
    onRetry,
    onUsage,
  });

  const candidate = (response.text ?? '').trim();
  if (
    candidate &&
    !needsTranslationRepair(trimmedSource, candidate, targetLanguage, inputLanguage)
  ) {
    return candidate;
  }

  const strictInstruction =
    targetLanguage === '繁體中文'
      ? `【強制翻譯任務】請將以下${sourceHint || '外語'}句子完整翻譯成「台灣繁體中文」，禁止保留原文不翻、輸出外語句子或回傳空白字串。即使原文只是半句、語氣詞或很長的從句，也必須完整翻成繁體中文，只輸出中文譯文。`
      : `STRICT TRANSLATION TASK: Translate the following text completely into ${targetLanguage}. Do NOT echo the source language and do NOT return an empty string even if it is a long, incomplete, or brief clause. Output ONLY the ${targetLanguage} translation.`;

  const { response: retryResponse } = await generateContentWithRetry({
    ai,
    contents: trimmedSource,
    baseConfig: {
      systemInstruction: `${strictInstruction}${vocabHint}`,
    },
    attempts: [
      { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.LOW },
      { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
    ],
    timeoutMs,
    retryBaseDelayMs: effectiveRetryDelayMs,
    hasExplicitRetryDelay,
    op: 'translateRepair',
    inputChars: trimmedSource.length,
    signal,
    onApiRequest,
    onRetry,
    onUsage,
  });

  const repaired = (retryResponse.text ?? '').trim();
  if (
    repaired &&
    (!needsTranslationRepair(trimmedSource, repaired, targetLanguage, inputLanguage) ||
      (targetLanguage === '繁體中文' && isShortProperNounSequence(trimmedSource)))
  ) {
    return repaired;
  }
  throw new Error('無法產出有效譯文，請點擊重試');
}

function parseBatchTranslationsJson(rawText: string): Map<string, string> {
  const result = new Map<string, string>();
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  if (!cleaned) return result;
  try {
    const parsed = JSON.parse(cleaned) as {
      translations?: Array<{ id?: unknown; translation?: unknown }>;
    };
    const entries = Array.isArray(parsed?.translations) ? parsed.translations : [];
    for (const entry of entries) {
      if (
        typeof entry?.id === 'string' &&
        entry.id.trim() &&
        typeof entry?.translation === 'string' &&
        entry.translation.trim()
      ) {
        result.set(entry.id.trim(), entry.translation.trim());
      }
    }
  } catch {
    // Missing entries fall back sequentially to translateUtteranceFast
  }
  return result;
}

/**
 * Translates a coalesced batch of finalized segments in a single Gemini request to conserve
 * Free Tier RPM quota, strictly keyed by segment `id`. Missing or echoed items fall back
 * sequentially without dropping or overwriting sibling segments.
 */
export async function translateSegmentBatch(params: {
  apiKey: string;
  items: ReadonlyArray<{ id: string; verbatimText: string }>;
  inputLanguage?: InputLanguageMode;
  targetLanguage: TargetLanguage;
  customVocabulary?: string;
  recentContext: string[];
  recentPairs?: ContextPair[];
  retryBaseDelayMs?: number;
  retryDelayMs?: number;
  timeoutMs?: number;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  onRetry?: (info: RetryEventInfo) => void;
  onApiRequest?: () => void;
  signal?: AbortSignal;
}): Promise<Map<string, { translatedText?: string; error?: string }>> {
  const {
    apiKey,
    items,
    inputLanguage,
    targetLanguage,
    customVocabulary,
    recentContext,
    recentPairs,
    retryBaseDelayMs,
    retryDelayMs,
    timeoutMs = 15_000,
    clientFactory = getCachedGeminiClient,
    onUsage,
    onRetry,
    onApiRequest,
    signal,
  } = params;

  if (signal?.aborted) {
    throw createAbortError();
  }

  const outcomes = new Map<string, { translatedText?: string; error?: string }>();
  const lexicalItems: Array<{ id: string; verbatimText: string }> = [];

  for (const item of items) {
    const trimmed = item.verbatimText.trim();
    if (!trimmed) continue;
    if (!/[\p{L}]/u.test(trimmed)) {
      outcomes.set(item.id, { translatedText: trimmed });
      continue;
    }
    lexicalItems.push({ id: item.id, verbatimText: trimmed });
  }

  if (lexicalItems.length === 0) {
    return outcomes;
  }

  if (lexicalItems.length === 1) {
    const only = lexicalItems[0];
    try {
      const translatedText = await translateUtteranceFast({
        apiKey,
        verbatimText: only.verbatimText,
        inputLanguage,
        targetLanguage,
        customVocabulary,
        recentContext,
        recentPairs,
        retryBaseDelayMs,
        retryDelayMs,
        timeoutMs,
        clientFactory,
        onUsage,
        onRetry,
        onApiRequest,
        signal,
      });
      outcomes.set(only.id, { translatedText });
    } catch (err) {
      if (signal?.aborted) {
        throw createAbortError();
      }
      outcomes.set(only.id, { error: formatTranslationErrorHint(err) });
    }
    return outcomes;
  }

  const hasExplicitRetryDelay =
    retryDelayMs !== undefined || retryBaseDelayMs !== undefined;
  const effectiveRetryDelayMs = retryDelayMs ?? retryBaseDelayMs ?? 1000;
  const totalChars = lexicalItems.reduce(
    (sum, it) => sum + it.verbatimText.length,
    0
  );
  const ai = clientFactory(apiKey);
  const fastThinkingLevel = resolveFastThinkingLevel(FAST_TEXT_MODEL);
  const sourceHint = describeSourceLanguageHint(inputLanguage);
  const sourceClause = sourceHint ? `（來源語音主要為${sourceHint}）` : '';
  const normalizedVocab = formatCustomVocabularyForPrompt(customVocabulary);
  const vocabHint = normalizedVocab ? `\n\n專有名詞詞庫參考：${normalizedVocab}` : '';
  const formattedContext = formatRecentContextLines(recentContext, recentPairs);
  const contextBlock = formattedContext
    ? `前文脈絡（僅供專有名詞與語意連貫參考，請勿重複翻譯前文）：\n${formattedContext}\n\n`
    : '';

  const payloadJson = JSON.stringify(
    lexicalItems.map((it) => ({ id: it.id, text: it.verbatimText }))
  );

  const instruction =
    targetLanguage === '繁體中文'
      ? `請將下方 JSON 陣列中每一筆語音原句${sourceClause}各自完整翻譯為自然通順的台灣慣用繁體中文，嚴格保留每筆原始 "id"，禁止合併、遺漏、回傳空白字串或直接複製外語原文。自動濾除口語贅詞並保留專有名詞精確性。`
      : `Translate each item in the JSON array below${sourceClause} completely and naturally into ${targetLanguage}. Strictly preserve every original "id"; never merge, omit, return empty strings, or echo source text untranslated.`;

  let parsedMap: Map<string, string>;
  try {
    const { response } = await generateContentWithRetry({
      ai,
      contents: `${contextBlock}待翻譯清單（JSON）：\n${payloadJson}`,
      baseConfig: {
        systemInstruction: `${instruction}${vocabHint}`,
        responseMimeType: 'application/json',
        responseJsonSchema: {
          type: 'object',
          properties: {
            translations: {
              type: 'array',
              items: {
                type: 'object',
                properties: {
                  id: { type: 'string' },
                  translation: { type: 'string' },
                },
                required: ['id', 'translation'],
              },
            },
          },
          required: ['translations'],
        },
      },
      attempts: [
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
        { model: FAST_TEXT_MODEL, thinkingLevel: fastThinkingLevel },
        { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
      ],
      timeoutMs,
      retryBaseDelayMs: effectiveRetryDelayMs,
      hasExplicitRetryDelay,
      op: 'translateBatch',
      inputChars: totalChars,
      signal,
      onApiRequest,
      onRetry,
      onUsage,
    });
    parsedMap = parseBatchTranslationsJson(response.text ?? '');
  } catch (err) {
    if (signal?.aborted) {
      throw createAbortError();
    }
    const hint = formatTranslationErrorHint(err);
    for (const item of lexicalItems) {
      outcomes.set(item.id, { error: hint });
    }
    return outcomes;
  }

  const runningPairs: ContextPair[] =
    recentPairs && recentPairs.length > 0
      ? recentPairs.slice(-4)
      : recentContext.slice(-4).map((v) => ({ verbatim: v }));

  for (const item of lexicalItems) {
    if (signal?.aborted) {
      throw createAbortError();
    }
    const candidate = parsedMap.get(item.id) ?? '';
    if (
      candidate &&
      !needsTranslationRepair(
        item.verbatimText,
        candidate,
        targetLanguage,
        inputLanguage
      )
    ) {
      outcomes.set(item.id, { translatedText: candidate });
      runningPairs.push({ verbatim: item.verbatimText, translated: candidate });
      continue;
    }

    try {
      const repaired = await translateUtteranceFast({
        apiKey,
        verbatimText: item.verbatimText,
        inputLanguage,
        targetLanguage,
        customVocabulary,
        recentContext: runningPairs.map((p) => p.verbatim),
        recentPairs: runningPairs.slice(-4),
        retryBaseDelayMs,
        retryDelayMs,
        timeoutMs,
        clientFactory,
        onUsage,
        onRetry,
        onApiRequest,
        signal,
      });
      outcomes.set(item.id, { translatedText: repaired });
      runningPairs.push({ verbatim: item.verbatimText, translated: repaired });
    } catch (err) {
      if (signal?.aborted) {
        throw createAbortError();
      }
      outcomes.set(item.id, { error: formatTranslationErrorHint(err) });
      runningPairs.push({ verbatim: item.verbatimText });
    }
  }

  return outcomes;
}

export interface AdaptivePacingConfig {
  /** Fast burst spacing while rolling 60s request count is strictly below this threshold */
  burstRequests: number;
  /** Interval (ms) used during burst capacity */
  burstIntervalMs: number;
  /** Rolling 60s RPM threshold at/above which steadyIntervalMs is enforced */
  highWaterRpm: number;
  /** Intermediate interval (ms) between burstRequests and highWaterRpm */
  mediumIntervalMs?: number;
  /** Conservative interval (ms) enforced at high RPM or after a 429 cooldown */
  steadyIntervalMs: number;
  /** Duration (ms) to hold conservative steadyIntervalMs after applyCooldown() (default: 120000) */
  penaltyDurationMs?: number;
}

export interface TranslationQueueOptions {
  /** Minimum delay (ms) enforced between starting consecutive jobs (default: 0) */
  minIntervalMs?: number;
  /** Maximum job starts allowed per rolling 60s window (default: Infinity) */
  maxRequestsPerMinute?: number;
  /** Optional adaptive burst-aware pacing that stays fast when idle and throttles under load or after 429 */
  adaptivePacing?: AdaptivePacingConfig;
  /** Optional label for debug logging */
  label?: string;
  /** Notifies UI when the queue pauses/resumes for rate-limit pacing or 429 cooldown */
  onPacingStateChange?: (state: {
    isThrottled: boolean;
    waitMs: number;
    pendingCount: number;
  }) => void;
}

/**
 * Concurrency-bounded, optionally rate-limited background queue.
 * Defaults to sequential execution (maxConcurrency = 1) to protect Gemini Free Tier (~15 RPM),
 * while allowing explicit higher concurrency for Paid Tier or legacy tests.
 */
export class ParallelTranslationQueue {
  private readonly maxConcurrency: number;
  private readonly minIntervalMs: number;
  private readonly maxRequestsPerMinute: number;
  private readonly adaptivePacing?: AdaptivePacingConfig;
  private readonly onPacingStateChange?: TranslationQueueOptions['onPacingStateChange'];
  private activeCount = 0;
  private lastStartAtMs = 0;
  private cooldownUntilMs = 0;
  private penaltyUntilMs = 0;
  private windowStarts: number[] = [];
  private pacingTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly queue: Array<() => Promise<void>> = [];
  private idleResolvers: Array<() => void> = [];

  constructor(maxConcurrency = 1, options?: TranslationQueueOptions) {
    this.maxConcurrency = Math.max(1, maxConcurrency);
    this.minIntervalMs = Math.max(0, options?.minIntervalMs ?? 0);
    this.maxRequestsPerMinute =
      options?.maxRequestsPerMinute !== undefined &&
      options.maxRequestsPerMinute > 0
        ? options.maxRequestsPerMinute
        : Infinity;
    this.adaptivePacing = options?.adaptivePacing;
    this.onPacingStateChange = options?.onPacingStateChange;
  }

  enqueue(task: () => Promise<void>): void {
    this.queue.push(task);
    this.pump();
  }

  /**
   * Records an API request issued outside queue dispatch (e.g. retries, repair fallbacks,
   * or concurrent summary streams) so RPM throttling reflects actual outbound traffic.
   */
  recordExternalRequest(now = Date.now()): void {
    if (!this.adaptivePacing && !Number.isFinite(this.maxRequestsPerMinute)) {
      return;
    }
    this.pruneWindow(now);
    this.windowStarts.push(now);
  }

  /**
   * Extends the queue cooldown after a 429 rate-limit response so subsequent jobs do not burst.
   */
  applyCooldown(ms: number): void {
    if (ms <= 0) return;
    const now = Date.now();
    this.cooldownUntilMs = Math.max(this.cooldownUntilMs, now + ms);
    if (this.adaptivePacing) {
      const penaltyMs = this.adaptivePacing.penaltyDurationMs ?? 120_000;
      this.penaltyUntilMs = Math.max(this.penaltyUntilMs, now + penaltyMs);
    }
  }

  /**
   * Returns true when a job is active, queued, waiting on pacing, or in a 429 cooldown window.
   */
  isBusyOrThrottled(): boolean {
    return (
      this.activeCount > 0 ||
      this.queue.length > 0 ||
      this.pacingTimer !== null ||
      Date.now() < this.cooldownUntilMs
    );
  }

  /**
   * When stopping recording, skips non-429 inter-request spacing if RPM headroom remains
   * so tail translations finish immediately instead of stalling on the timer.
   */
  expediteIfSafe(): void {
    if (!this.pacingTimer) return;
    const now = Date.now();
    if (now < this.cooldownUntilMs) return;
    this.pruneWindow(now);
    if (
      Number.isFinite(this.maxRequestsPerMinute) &&
      this.windowStarts.length >= this.maxRequestsPerMinute
    ) {
      return;
    }
    clearTimeout(this.pacingTimer);
    this.pacingTimer = null;
    this.lastStartAtMs = 0;
    this.pump();
  }

  private pruneWindow(now: number): void {
    const cutoff = now - 60_000;
    while (this.windowStarts.length > 0 && this.windowStarts[0] <= cutoff) {
      this.windowStarts.shift();
    }
  }

  private getEffectiveMinIntervalMs(now: number): number {
    if (!this.adaptivePacing) {
      return this.minIntervalMs;
    }
    const {
      burstRequests,
      burstIntervalMs,
      highWaterRpm,
      mediumIntervalMs,
      steadyIntervalMs,
    } = this.adaptivePacing;
    const recentRpm = this.windowStarts.length;
    if (now < this.penaltyUntilMs || recentRpm >= highWaterRpm) {
      return steadyIntervalMs;
    }
    if (recentRpm < burstRequests) {
      return burstIntervalMs;
    }
    return mediumIntervalMs ?? Math.round((burstIntervalMs + steadyIntervalMs) / 2);
  }

  private getRequiredDelayMs(now: number): number {
    if (this.adaptivePacing || Number.isFinite(this.maxRequestsPerMinute)) {
      this.pruneWindow(now);
    }

    const effectiveMinInterval = this.getEffectiveMinIntervalMs(now);
    const intervalDelay =
      effectiveMinInterval > 0 && this.lastStartAtMs > 0
        ? Math.max(0, this.lastStartAtMs + effectiveMinInterval - now)
        : 0;
    const cooldownDelay = Math.max(0, this.cooldownUntilMs - now);

    let rpmDelay = 0;
    if (
      Number.isFinite(this.maxRequestsPerMinute) &&
      this.windowStarts.length >= this.maxRequestsPerMinute
    ) {
      rpmDelay = Math.max(0, this.windowStarts[0] + 60_000 - now);
    }

    return Math.max(intervalDelay, cooldownDelay, rpmDelay);
  }

  private pump(): void {
    if (this.pacingTimer) {
      return;
    }

    while (this.activeCount < this.maxConcurrency && this.queue.length > 0) {
      const now = Date.now();
      const delayMs = this.getRequiredDelayMs(now);
      if (delayMs > 0) {
        this.onPacingStateChange?.({
          isThrottled: true,
          waitMs: delayMs,
          pendingCount: this.pendingCount,
        });
        this.pacingTimer = setTimeout(() => {
          this.pacingTimer = null;
          this.pump();
        }, delayMs);
        return;
      }

      const job = this.queue.shift();
      if (!job) break;
      this.activeCount++;
      this.lastStartAtMs = now;
      if (this.adaptivePacing || Number.isFinite(this.maxRequestsPerMinute)) {
        this.windowStarts.push(now);
      }
      this.onPacingStateChange?.({
        isThrottled: false,
        waitMs: 0,
        pendingCount: this.pendingCount,
      });

      job()
        .catch(() => {
          // Individual job errors are handled inside the task callback
        })
        .finally(() => {
          this.activeCount--;
          if (this.activeCount === 0 && this.queue.length === 0) {
            this.onPacingStateChange?.({
              isThrottled: false,
              waitMs: 0,
              pendingCount: 0,
            });
            const resolvers = this.idleResolvers.splice(0);
            for (const r of resolvers) r();
          } else {
            this.pump();
          }
        });
    }
  }

  /**
   * Drops all queued tasks that have not yet started and resolves idle waiters if nothing is in-flight.
   */
  clear(): void {
    if (this.pacingTimer) {
      clearTimeout(this.pacingTimer);
      this.pacingTimer = null;
    }
    this.cooldownUntilMs = 0;
    this.penaltyUntilMs = 0;
    this.queue.length = 0;
    this.onPacingStateChange?.({
      isThrottled: false,
      waitMs: 0,
      pendingCount: this.activeCount,
    });
    if (this.activeCount === 0) {
      const resolvers = this.idleResolvers.splice(0);
      for (const r of resolvers) r();
    }
  }

  get pendingCount(): number {
    return this.activeCount + this.queue.length;
  }

  /**
   * Resolves once all currently queued utterance translations finish, bounded by maxWaitMs.
   */
  async waitForIdle(maxWaitMs = 2400): Promise<void> {
    if (this.activeCount === 0 && this.queue.length === 0) {
      return;
    }
    await new Promise<void>((resolve) => {
      let settled = false;
      let timerId: ReturnType<typeof setTimeout> | undefined;
      const done = () => {
        if (settled) return;
        settled = true;
        if (timerId !== undefined) {
          clearTimeout(timerId);
        }
        const idx = this.idleResolvers.indexOf(done);
        if (idx !== -1) {
          this.idleResolvers.splice(idx, 1);
        }
        resolve();
      };
      this.idleResolvers.push(done);
      timerId = setTimeout(done, maxWaitMs);
    });
  }
}

/**
 * Streams a generation and consumes chunks, retrying transient overload errors (503/429...)
 * and chunk stalls both before stream open AND mid-stream with exponential backoff, falling back to FAST_TEXT_MODEL.
 */
async function consumeStreamWithRetry(params: {
  ai: GoogleGenAI;
  contents: string;
  systemInstruction?: string;
  onChunk: (accumulatedText: string) => void;
  signal?: AbortSignal;
  retryBaseDelayMs?: number;
  timeoutMs?: number;
  chunkTimeoutMs?: number;
  op?: string;
  onApiRequest?: () => void;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<string> {
  const {
    ai,
    contents,
    systemInstruction,
    onChunk,
    signal,
    retryBaseDelayMs,
    timeoutMs = 25_000,
    chunkTimeoutMs = 15_000,
    op = 'stream',
    onApiRequest,
    onUsage,
  } = params;
  const hasExplicitRetryDelay = retryBaseDelayMs !== undefined;
  const effectiveRetryBaseMs = retryBaseDelayMs ?? 800;
  const attempts: TrackedModelId[] = [
    SUMMARY_AND_QA_MODEL,
    SUMMARY_AND_QA_MODEL,
    SUMMARY_AND_QA_MODEL,
    FAST_TEXT_MODEL,
    FAST_TEXT_MODEL,
  ];
  let lastErr: unknown;

  for (let i = 0; i < attempts.length; i++) {
    if (signal?.aborted) {
      throw createAbortError();
    }

    const attemptModel = attempts[i];
    let accumulated = '';
    let latestUsage: unknown;
    let shouldReportUsage = false;
    let iterator: AsyncIterator<Awaited<ReturnType<GoogleGenAI['models']['generateContentStream']>> extends AsyncIterable<infer TChunk> ? TChunk : never> | undefined;

    const streamConfig = {
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      ...(systemInstruction ? { systemInstruction } : {}),
      ...(signal ? { abortSignal: signal } : {}),
    };

    const rpm = recordApiRequestTimestamp();
    onApiRequest?.();
    const t0 = Date.now();

    try {
      const stream = await raceWithTimeoutAndAbort(
        ai.models.generateContentStream({
          model: attemptModel,
          contents,
          config: streamConfig,
        }),
        timeoutMs,
        attemptModel,
        signal
      );
      if (signal?.aborted) {
        throw createAbortError();
      }

      iterator = stream[Symbol.asyncIterator]();
      while (true) {
        const next = await raceWithTimeoutAndAbort(
          iterator.next(),
          chunkTimeoutMs,
          attemptModel,
          signal
        );
        if (next.done) break;
        const chunk = next.value;
        if (signal?.aborted) {
          shouldReportUsage = true;
          throw createAbortError();
        }
        const rawUsage = getRawUsageMetadata(chunk);
        if (rawUsage) {
          latestUsage = rawUsage;
        }
        const piece = chunk.text ?? '';
        if (piece) {
          accumulated += piece;
          onChunk(accumulated);
        }
      }

      logApiResponse({
        model: attemptModel,
        op,
        status: 200,
        rpm,
        latencyMs: Date.now() - t0,
        chars: contents.length,
      });
      shouldReportUsage = true;
      return accumulated.trim();
    } catch (err) {
      if (signal?.aborted) {
        shouldReportUsage = true;
        throw createAbortError();
      }
      lastErr = err;
      const statusCode = extractHttpStatus(err);
      const rateLimited = isRateLimitError(err);
      logApiResponse({
        model: attemptModel,
        op,
        status: statusCode ?? 'ERR',
        rpm,
        latencyMs: Date.now() - t0,
        chars: contents.length,
        rateLimited,
      });

      if (!isTransientError(err) || i === attempts.length - 1) {
        shouldReportUsage = true;
        throw err;
      }
      if (accumulated) {
        onChunk('');
      }

      let waitMs: number;
      if (hasExplicitRetryDelay) {
        waitMs = effectiveRetryBaseMs * 2 ** Math.min(i, 3);
      } else if (rateLimited) {
        const computed = Math.min(30_000, 3000 * 2 ** Math.min(i, 3));
        const retryAfter = extractRetryAfterMs(err);
        waitMs = Math.min(
          30_000,
          Math.max(computed, retryAfter ?? 0) + Math.round(Math.random() * 400)
        );
      } else {
        waitMs = effectiveRetryBaseMs * 2 ** Math.min(i, 3);
      }

      logRetryEvent({
        model: attemptModel,
        op,
        attempt: i + 1,
        maxAttempts: attempts.length - 1,
        waitMs,
        status: statusCode,
        isRateLimited: rateLimited,
        reason: formatTranslationErrorHint(err),
      });

      await waitWithAbort(waitMs, signal);
    } finally {
      if (iterator && typeof iterator.return === 'function') {
        void Promise.resolve(iterator.return()).catch(() => {});
      }
      if (latestUsage && shouldReportUsage) {
        reportUsageMetadata(attemptModel, latestUsage, onUsage);
      }
    }
  }

  throw lastErr;
}

export const SUMMARY_PROMPT = `請以「台灣繁體中文」輸出極精煉、好讀的錄音重點總結，嚴格使用以下三個 Markdown 標題，且所有內容皆以條列式（- ）呈現（請勿標註任何時間戳記）：
### 💡 主要重點
（以精煉條列式列出這段錄音最核心的 3～5 個主要重點與結論）
### 📌 細節整理
（去蕪存菁條列關鍵脈絡、討論內容、論點或重要細節）
### 🔍 專有名詞
（條列提到的專有名詞、專業術語或關鍵概念解釋；若無特定專有名詞則寫「- 無特定專有名詞」）`;

export function buildSummaryPrompt(targetLanguage: TargetLanguage = '繁體中文'): string {
  switch (targetLanguage) {
    case 'English':
      return `Summarize the transcript below concisely in natural English using strictly these three Markdown headings, with bullet points (- ) for all items and NO timestamps:
### 💡 主要重點
(List the 3–5 core takeaways and conclusions as concise bullet points)
### 📌 細節整理
(Summarize key context, discussion points, arguments, and important details as concise bullet points)
### 🔍 專有名詞
(List proper nouns, technical terms, or key concepts with brief explanations; write "- None" if none)`;
    case '日本語':
      return `以下の文字起こし内容を、自然な日本語で簡潔かつ分かりやすく要約してください。必ず以下の3つのMarkdown見出しのみを使用し、すべての内容を箇条書き（- ）で記述してください（タイムスタンプは記載しないでください）：
### 💡 主要重點
（録音内容の最も重要な3〜5つのポイントと結論を簡潔に箇条書き）
### 📌 細節整理
（重要な文脈、議論の内容、論点、詳細情報を整理して箇条書き）
### 🔍 專有名詞
（登場した固有名詞・専門用語・重要概念の解説を箇条書き。該当がない場合は「- 特になし」と記載）`;
    case '한국어':
      return `아래 녹음 내용을 자연스러운 한국어로 핵심만 간결하게 요약해 주세요. 반드시 다음 3개의 Markdown 제목만 사용하고 모든 내용은 글머리 기호(- )로 작성하세요(타임스탬프는 표기하지 마세요):
### 💡 主要重點
(녹음의 핵심 요점과 결론 3~5가지를 간결하게 정리)
### 📌 細節整理
(주요 맥락, 논의 내용, 논점 및 세부 사항을 정리)
### 🔍 專有名詞
(언급된 고유명사, 전문 용어 또는 핵심 개념 설명; 없으면 "- 해당 없음" 작성)`;
    case '繁體中文':
    default:
      return SUMMARY_PROMPT;
  }
}

/**
 * Streams structured summary immediately upon pressing Stop using SUMMARY_AND_QA_MODEL (default: gemini-helium, LOW thinking).
 */
export async function streamStructuredSummary(params: {
  apiKey: string;
  segments: TranscriptSegment[];
  targetLanguage?: TargetLanguage;
  customVocabulary?: string;
  onChunk: (accumulatedMarkdown: string) => void;
  signal?: AbortSignal;
  retryBaseDelayMs?: number;
  timeoutMs?: number;
  chunkTimeoutMs?: number;
  clientFactory?: GenAIClientFactory;
  onApiRequest?: () => void;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<string> {
  const {
    apiKey,
    segments,
    targetLanguage = '繁體中文',
    customVocabulary,
    onChunk,
    signal,
    retryBaseDelayMs,
    timeoutMs,
    chunkTimeoutMs,
    clientFactory = getCachedGeminiClient,
    onApiRequest,
    onUsage,
  } = params;
  if (signal?.aborted) {
    throw createAbortError();
  }

  const validSegments = segments.filter(
    (s) => !s.audioRetryPending && s.verbatimText.trim().length > 0
  );
  if (validSegments.length === 0) {
    const emptyMsg =
      targetLanguage === 'English'
        ? '### 💡 主要重點\n- No audible speech detected. Please check microphone input and try again.'
        : targetLanguage === '日本語'
        ? '### 💡 主要重點\n- 音声が検出されませんでした。マイク音量をご確認のうえ再試行してください。'
        : targetLanguage === '한국어'
        ? '### 💡 主要重點\n- 음성이 감지되지 않았습니다. 마이크 입력을 확인한 후 다시 시도해 주세요.'
        : '### 💡 主要重點\n- 未偵測到語音內容，請確認麥克風音量後重試。';
    onChunk(emptyMsg);
    return emptyMsg;
  }

  const ai = clientFactory(apiKey);
  const transcriptBody = validSegments.map((s) => s.verbatimText).join('\n');
  const summaryPrompt = buildSummaryPrompt(targetLanguage);
  const normalizedVocab = formatCustomVocabularyForPrompt(customVocabulary);
  const vocabBlock = normalizedVocab
    ? `\n\n專有名詞詞庫參考（請確保摘要/專有名詞拼寫與此一致）：${normalizedVocab}`
    : '';

  return consumeStreamWithRetry({
    ai,
    systemInstruction: `${summaryPrompt}${vocabBlock}`,
    contents: `錄音逐字稿原文：\n${transcriptBody}`,
    onChunk,
    signal,
    retryBaseDelayMs,
    timeoutMs,
    chunkTimeoutMs,
    op: 'streamSummary',
    onApiRequest,
    onUsage,
  });
}

/**
 * Streams multi-turn AI follow-up answers grounded on the recording transcript
 * using SUMMARY_AND_QA_MODEL (default: gemini-helium, LOW thinking).
 */
export async function streamFollowUpAnswer(params: {
  apiKey: string;
  segments: TranscriptSegment[];
  summaryMarkdown: string;
  chatHistory: ChatMessage[];
  question: string;
  targetLanguage?: TargetLanguage;
  customVocabulary?: string;
  onChunk: (accumulatedAnswer: string) => void;
  signal?: AbortSignal;
  retryBaseDelayMs?: number;
  timeoutMs?: number;
  chunkTimeoutMs?: number;
  clientFactory?: GenAIClientFactory;
  onApiRequest?: () => void;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<string> {
  const {
    apiKey,
    segments,
    summaryMarkdown,
    chatHistory,
    question,
    targetLanguage = '繁體中文',
    customVocabulary,
    onChunk,
    signal,
    retryBaseDelayMs,
    timeoutMs,
    chunkTimeoutMs,
    clientFactory = getCachedGeminiClient,
    onApiRequest,
    onUsage,
  } = params;
  if (signal?.aborted) {
    throw createAbortError();
  }
  const ai = clientFactory(apiKey);

  const transcriptText = segments
    .filter((s) => !s.audioRetryPending)
    .map((s) => s.verbatimText.trim() || s.translatedText.trim())
    .filter(Boolean)
    .join('\n');

  const validHistory = chatHistory.filter((m) => !m.isError);
  const historyText =
    validHistory.length > 0
      ? `\n先前對話紀錄：\n${validHistory
          .slice(-6)
          .map((m) => `${m.role === 'user' ? '使用者' : 'AI'}: ${m.content}`)
          .join('\n')}\n`
      : '';

  const normalizedVocab = formatCustomVocabularyForPrompt(customVocabulary);
  const vocabBlock = normalizedVocab
    ? `\n專有名詞詞庫參考：${normalizedVocab}`
    : '';

  const replyLangLabel =
    targetLanguage === '繁體中文' ? '台灣繁體中文' : targetLanguage;

  const systemInstruction = `你是一位精準快速的錄音內容分析助手。請根據提供的「錄音逐字稿」與「摘要」回答使用者的追問。
規則：
1. 請以「${replyLangLabel}」簡潔回答，直擊重點，請勿標註時間戳記。
2. 若錄音中完全沒有提及該資訊，請誠實說明錄音未提及，不要編造。${vocabBlock}`;

  const contents = `錄音摘要：
${summaryMarkdown}

錄音逐字稿：
${transcriptText}
${historyText}
使用者問題：${question}`;

  return consumeStreamWithRetry({
    ai,
    systemInstruction,
    contents,
    onChunk,
    signal,
    retryBaseDelayMs,
    timeoutMs,
    chunkTimeoutMs,
    op: 'streamFollowUp',
    onApiRequest,
    onUsage,
  });
}
