import { AudioTranscriptionConfigMode, GoogleGenAI, ThinkingLevel } from '@google/genai';
import type {
  ChatMessage,
  InputLanguageMode,
  TargetLanguage,
  TranscriptSegment,
} from '../types/recording';
import { resolveBcp47LanguageCodes } from '../types/recording';
import type { ApiTokenUsageDelta, TrackedModelId } from '../types/usage';
import { extractGenerateContentUsage, usageMonitor } from './usageMonitor';

export const FAST_TEXT_MODEL = 'gemini-3.5-flash-lite';
export const BATCH_TRANSCRIBE_MODEL = 'gemini-transcribe-1' as const;
export const SUMMARY_AND_QA_MODEL = 'gemini-4-hydrogen';

export type GenAIClientFactory = (apiKey: string) => GoogleGenAI;

function createClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    httpOptions: { apiVersion: 'v1beta' },
  });
}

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

async function withTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
  label: string
): Promise<T> {
  if (timeoutMs <= 0 || !Number.isFinite(timeoutMs)) {
    return promise;
  }
  promise.catch(() => {});
  let timerId: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_, reject) => {
    timerId = setTimeout(() => {
      reject(new Error(`${label} timed out after ${timeoutMs}ms`));
    }, timeoutMs);
  });
  try {
    return await Promise.race([promise, timeoutPromise]);
  } finally {
    if (timerId !== undefined) {
      clearTimeout(timerId);
    }
  }
}

type GenerateContentReq = Parameters<GoogleGenAI['models']['generateContent']>[0];
type GenerateContentRes = Awaited<ReturnType<GoogleGenAI['models']['generateContent']>>;

async function generateContentWithRetry(params: {
  ai: GoogleGenAI;
  contents: GenerateContentReq['contents'];
  baseConfig?: GenerateContentReq['config'];
  attempts: ReadonlyArray<{ model: TrackedModelId; thinkingLevel?: ThinkingLevel }>;
  timeoutMs: number;
  retryBaseDelayMs?: number;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<{ response: GenerateContentRes; model: TrackedModelId }> {
  const {
    ai,
    contents,
    baseConfig,
    attempts,
    timeoutMs,
    retryBaseDelayMs = 450,
    onUsage,
  } = params;

  let lastErr: unknown;
  for (let i = 0; i < attempts.length; i++) {
    const attempt = attempts[i];
    const config: GenerateContentReq['config'] =
      attempt.thinkingLevel !== undefined
        ? {
            ...(baseConfig ?? {}),
            thinkingConfig: { thinkingLevel: attempt.thinkingLevel },
          }
        : baseConfig !== undefined
        ? { ...baseConfig }
        : undefined;

    try {
      const response = await withTimeout(
        ai.models.generateContent({
          model: attempt.model,
          contents,
          ...(config !== undefined ? { config } : {}),
        }),
        timeoutMs,
        attempt.model
      );
      reportUsageMetadata(attempt.model, getRawUsageMetadata(response), onUsage);
      return { response, model: attempt.model };
    } catch (err) {
      lastErr = err;
      if (!isTransientError(err) || i === attempts.length - 1) {
        throw err;
      }
      const waitMs =
        retryBaseDelayMs > 0
          ? Math.round(retryBaseDelayMs * 2 ** Math.min(i, 3) + Math.random() * 120)
          : 0;
      if (waitMs > 0) {
        await new Promise((r) => setTimeout(r, waitMs));
      }
    }
  }
  throw lastErr;
}

function describeSourceLanguageHint(mode?: InputLanguageMode): string {
  switch (mode) {
    case 'en-US':
      return '英文 (English)';
    case 'de-DE':
      return '德文 (Deutsch)';
    case 'en-de':
      return '英文與德文雙語 (English / Deutsch)';
    default:
      return '';
  }
}

/**
 * Verifies that a user-entered Gemini API key is valid in <1 second.
 */
export async function verifyGeminiApiKey(
  apiKey: string,
  options?: {
    clientFactory?: GenAIClientFactory;
    onUsage?: (delta: ApiTokenUsageDelta) => void;
  }
): Promise<void> {
  const trimmed = apiKey.trim();
  if (!trimmed) {
    throw new Error('請先輸入 Gemini API Key。');
  }
  const ai = (options?.clientFactory ?? createClient)(trimmed);
  const response = await ai.models.generateContent({
    model: FAST_TEXT_MODEL,
    contents: 'Reply OK',
    config: {
      maxOutputTokens: 6,
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.MINIMAL,
      },
    },
  });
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
  inputLanguage?: InputLanguageMode;
  customVocabulary?: string;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  retryDelayMs?: number;
  timeoutMs?: number;
}): Promise<string> {
  const {
    apiKey,
    wavBase64,
    inputLanguage,
    customVocabulary,
    clientFactory = createClient,
    onUsage,
    retryDelayMs = 450,
    timeoutMs = 20_000,
  } = params;
  const ai = clientFactory(apiKey);
  const languageCodes = inputLanguage ? resolveBcp47LanguageCodes(inputLanguage) : [];
  const vocabTerms = parseCustomVocabularyTerms(customVocabulary);

  const { response } = await generateContentWithRetry({
    ai,
    contents: [{ inlineData: { mimeType: 'audio/wav', data: wavBase64 } }],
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
    retryBaseDelayMs: retryDelayMs,
    onUsage,
  });

  return extractAudioTranscriptionText(response);
}

export function parseCustomVocabularyTerms(raw?: string, maxTerms = 1000): string[] {
  return (raw ?? '')
    .split(/[,，\n]/)
    .map((t) => t.trim())
    .filter(Boolean)
    .slice(0, maxTerms);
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

    if (!isForeignSource || (wordCount <= 1 && srcLatin < 15)) {
      return false;
    }

    if (transHan === 0) return true;
    if (normalizeForCompare(translatedText) === normalizeForCompare(verbatimText)) {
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
    const unescapeJsonString = (s: string): string =>
      s
        .replace(/\\n/g, '\n')
        .replace(/\\"/g, '"')
        .replace(/\\\\/g, '\\')
        .trim();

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
 * Sends a VAD-trimmed spoken utterance WAV to `gemini-3.5-flash-lite` ($0.30/1M audio input)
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
  overlapFromPrevious?: boolean;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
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
    overlapFromPrevious = false,
    clientFactory,
    onUsage,
    retryDelayMs = 450,
    timeoutMs,
  } = params;

  const wavTimeoutMs = timeoutMs ?? 20_000;
  const ai = clientFactory ? clientFactory(apiKey) : createClient(apiKey);
  const langHintStr = describeSourceLanguageHint(inputLanguage);
  const langHint = langHintStr ? `\n主要語音語言提示：${langHintStr}。` : '';
  const vocabHint = customVocabulary?.trim()
    ? `\n專有名詞詞庫提示：${customVocabulary.trim()}。`
    : '';
  const overlapNote =
    overlapFromPrevious && recentContext.length > 0
      ? '\n注意：本段開頭可能包含約 0.4 秒與上一句尾端重疊的緩衝音訊，若重疊字詞已出現在上一句結尾請避免重複輸出，但切勿漏掉任何新字詞。'
      : '';
  const contextBlock =
    recentContext.length > 0
      ? `\n前文脈絡（僅供專有名詞、代名詞與語意連貫參考；請仍完整轉錄本段音訊實際聽到的所有內容）：\n${recentContext
          .slice(-3)
          .map((c, idx) => `${idx + 1}. ${c}`)
          .join('\n')}${overlapNote}`
      : '';

  const translationRule =
    targetLanguage === '繁體中文'
      ? '必須將整段話精準翻譯為自然通順的台灣慣用繁體中文（即使長句或只切到半句也要翻成繁體中文，嚴禁直接複製德文或英文原句當作譯文），自動濾除口語贅詞（如 um, uh, äh, ähm, 那個）並保留專業術語精確性。'
      : `Must translate the entire utterance completely into ${targetLanguage} (never copy the source language text into translation even on long or partial clauses), removing spoken filler words while preserving technical proper nouns.`;

  const prompt = `請聽取這段語音，一次完成「原文逐字稿」與「${targetLanguage}翻譯」，並嚴格以 JSON 物件回覆：

規則：
1. "verbatim"：從頭到尾完整、忠實地轉錄音訊中聽到的每一個字詞（包含句首與句尾的短字、連接詞、冠詞、介系詞與輕聲收尾詞，切勿省略或截斷），保留說話者的原語言文字與專有名詞拼寫。僅當整段音訊完全只有背景雜音、呼吸聲、咳嗽或靜音而無任何可辨識人聲詞彙時，才回傳 {"verbatim": "", "translation": "", "language": ""}。
2. "translation"：${translationRule}${langHint}${vocabHint}${contextBlock}`;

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
          text: prompt,
        },
      ],
      baseConfig: {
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
        { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
        { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
        { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
      ],
      timeoutMs: wavTimeoutMs,
      retryBaseDelayMs: retryDelayMs,
      onUsage,
    });
    parsed = parseEcoUtteranceJson(response.text ?? '');
  } catch (err) {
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
      retryDelayMs,
      timeoutMs: wavTimeoutMs,
    });
    if (!fallbackVerbatim) {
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
        clientFactory,
        onUsage,
        retryDelayMs,
        timeoutMs,
      });
      return {
        verbatimText: fallbackVerbatim,
        translatedText: fallbackTranslated,
      };
    } catch {
      return {
        verbatimText: fallbackVerbatim,
        translatedText: '',
        translationFailed: true,
      };
    }
  }

  if (!parsed.verbatimText) {
    return parsed;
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
        clientFactory,
        onUsage,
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
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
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
    clientFactory = createClient,
    onUsage,
    retryDelayMs = 450,
    timeoutMs = 12_000,
  } = params;

  const trimmedSource = verbatimText.trim();
  if (!trimmedSource) {
    return '';
  }
  if (!/[\p{L}]/u.test(trimmedSource)) {
    return trimmedSource;
  }

  const ai = clientFactory(apiKey);

  const sourceHint = describeSourceLanguageHint(inputLanguage);
  const sourceClause = sourceHint ? `（來源語音主要為${sourceHint}）` : '';

  const vocabHint = customVocabulary?.trim()
    ? `專有名詞詞庫參考（請保留正確專有名詞拼寫或使用慣用譯法）：${customVocabulary.trim()}\n\n`
    : '';

  const contextBlock =
    recentContext.length > 0
      ? `前文脈絡（僅供專有名詞與指代參考，請勿重複翻譯前文）：\n${recentContext
          .slice(-3)
          .map((c, idx) => `${idx + 1}. ${c}`)
          .join('\n')}\n\n`
      : '';

  const langInstruction =
    targetLanguage === '繁體中文'
      ? `請將下方「當前語音原句」${sourceClause}完整翻譯為自然、通順的台灣慣用繁體中文。即使原句很長、只講到半句、或僅為簡短語氣詞/猶豫詞（例如 um, uh, ähm, mhm），也必須輸出簡短自然的台灣繁體中文（如「嗯⋯」「好的」），切勿回傳空白字串，更嚴禁直接複製外語原文。若原句包含主體內容與口語贅詞（如 um, uh, äh, ähm, also）請自動濾除贅詞，並精準處理學術或專業術語。只輸出中文譯文，不要加任何解釋或引號。`
      : `Translate the "Current Utterance"${sourceClause} below completely and naturally into ${targetLanguage}, even if it is a long or incomplete clause. Never echo the source language untranslated and never return an empty string (even for brief filler words or backchannels, output a brief natural equivalent in ${targetLanguage}); remove spoken filler words when translating full phrases while preserving technical proper nouns. Output ONLY the ${targetLanguage} text with no quotes or explanation.`;

  const { response } = await generateContentWithRetry({
    ai,
    contents: `${langInstruction}\n\n${vocabHint}${contextBlock}當前語音原句：\n${trimmedSource}`,
    attempts: [
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
      { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
    ],
    timeoutMs,
    retryBaseDelayMs: retryDelayMs,
    onUsage,
  });

  const candidate = (response.text ?? '').trim();
  if (
    candidate &&
    !needsTranslationRepair(trimmedSource, candidate, targetLanguage, inputLanguage)
  ) {
    return candidate;
  }

  const strictPrompt =
    targetLanguage === '繁體中文'
      ? `【強制翻譯任務】請將以下${sourceHint || '外語'}句子完整翻譯成「台灣繁體中文」，禁止保留原文不翻、輸出外語句子或回傳空白字串。即使原文只是半句、語氣詞或很長的從句，也必須完整翻成繁體中文，只輸出中文譯文：\n\n${trimmedSource}`
      : `STRICT TRANSLATION TASK: Translate the following text completely into ${targetLanguage}. Do NOT echo the source language and do NOT return an empty string even if it is a long, incomplete, or brief clause. Output ONLY the ${targetLanguage} translation:\n\n${trimmedSource}`;

  const { response: retryResponse } = await generateContentWithRetry({
    ai,
    contents: strictPrompt,
    attempts: [
      { model: SUMMARY_AND_QA_MODEL, thinkingLevel: ThinkingLevel.LOW },
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.LOW },
      { model: FAST_TEXT_MODEL, thinkingLevel: ThinkingLevel.MINIMAL },
    ],
    timeoutMs,
    retryBaseDelayMs: retryDelayMs,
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

/**
 * Concurrency-bounded background translation queue so utterances are translated in parallel
 * while the user is speaking, guaranteeing <1s tail translation when Stop is pressed even on 30-min meetings.
 */
export class ParallelTranslationQueue {
  private readonly maxConcurrency: number;
  private activeCount = 0;
  private readonly queue: Array<() => Promise<void>> = [];
  private idleResolvers: Array<() => void> = [];

  constructor(maxConcurrency = 3) {
    this.maxConcurrency = maxConcurrency;
  }

  enqueue(task: () => Promise<void>): void {
    this.queue.push(task);
    this.pump();
  }

  private pump(): void {
    while (this.activeCount < this.maxConcurrency && this.queue.length > 0) {
      const job = this.queue.shift();
      if (!job) break;
      this.activeCount++;
      job()
        .catch(() => {
          // Individual job errors are handled inside the task callback
        })
        .finally(() => {
          this.activeCount--;
          if (this.activeCount === 0 && this.queue.length === 0) {
            const resolvers = this.idleResolvers.splice(0);
            for (const r of resolvers) r();
          } else {
            this.pump();
          }
        });
    }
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
 * Opens a streaming generation, retrying transient overload errors (503/429...)
 * with exponential backoff, then falling back to FAST_TEXT_MODEL.
 */
async function openStreamWithRetry(
  ai: GoogleGenAI,
  contents: string
): Promise<{
  stream: Awaited<ReturnType<GoogleGenAI['models']['generateContentStream']>>;
  model: TrackedModelId;
}> {
  const attempts: TrackedModelId[] = [
    SUMMARY_AND_QA_MODEL,
    SUMMARY_AND_QA_MODEL,
    SUMMARY_AND_QA_MODEL,
    FAST_TEXT_MODEL,
    FAST_TEXT_MODEL,
  ];
  let lastErr: unknown;
  for (let i = 0; i < attempts.length; i++) {
    try {
      const stream = await ai.models.generateContentStream({
        model: attempts[i],
        contents,
        config: { thinkingConfig: { thinkingLevel: ThinkingLevel.LOW } },
      });
      return { stream, model: attempts[i] };
    } catch (err) {
      lastErr = err;
      if (!isTransientError(err)) throw err;
      if (i < attempts.length - 1) {
        await new Promise((r) => setTimeout(r, 800 * 2 ** Math.min(i, 3)));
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

/**
 * Streams structured summary immediately upon pressing Stop using gemini-4-hydrogen (LOW thinking).
 */
export async function streamStructuredSummary(params: {
  apiKey: string;
  segments: TranscriptSegment[];
  onChunk: (accumulatedMarkdown: string) => void;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<string> {
  const {
    apiKey,
    segments,
    onChunk,
    clientFactory = createClient,
    onUsage,
  } = params;
  if (segments.length === 0) {
    const emptyMsg = '### 💡 主要重點\n- 未偵測到語音內容，請確認麥克風音量後重試。';
    onChunk(emptyMsg);
    return emptyMsg;
  }

  const ai = clientFactory(apiKey);
  const transcriptBody = segments.map((s) => s.verbatimText).join('\n');

  const { stream, model: usedModel } = await openStreamWithRetry(
    ai,
    `${SUMMARY_PROMPT}

---
錄音逐字稿原文：
${transcriptBody}`
  );

  let accumulated = '';
  let latestUsage: unknown;
  try {
    for await (const chunk of stream) {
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
  } finally {
    if (latestUsage) {
      reportUsageMetadata(usedModel, latestUsage, onUsage);
    }
  }

  return accumulated.trim();
}

/**
 * Streams multi-turn AI follow-up answers grounded on the recording transcript
 * using gemini-4-hydrogen (LOW thinking).
 */
export async function streamFollowUpAnswer(params: {
  apiKey: string;
  segments: TranscriptSegment[];
  summaryMarkdown: string;
  chatHistory: ChatMessage[];
  question: string;
  onChunk: (accumulatedAnswer: string) => void;
  clientFactory?: GenAIClientFactory;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
}): Promise<string> {
  const {
    apiKey,
    segments,
    summaryMarkdown,
    chatHistory,
    question,
    onChunk,
    clientFactory = createClient,
    onUsage,
  } = params;
  const ai = clientFactory(apiKey);

  const transcriptText = segments
    .map(
      (s) =>
        `原文: ${s.verbatimText}${
          s.translatedText ? ` | 譯文: ${s.translatedText}` : ''
        }`
    )
    .join('\n');

  const historyText =
    chatHistory.length > 0
      ? `\n先前對話紀錄：\n${chatHistory
          .slice(-6)
          .map((m) => `${m.role === 'user' ? '使用者' : 'AI'}: ${m.content}`)
          .join('\n')}\n`
      : '';

  const prompt = `你是一位精準快速的錄音內容分析助手。請根據下方提供的「錄音逐字稿」與「摘要」回答使用者的追問。
規則：
1. 請以台灣繁體中文簡潔回答，直擊重點，請勿標註時間戳記。
2. 若錄音中完全沒有提及該資訊，請誠實說明錄音未提及，不要編造。

---
錄音摘要：
${summaryMarkdown}

錄音逐字稿：
${transcriptText}
${historyText}
使用者問題：${question}`;

  const { stream, model: usedModel } = await openStreamWithRetry(
    ai,
    prompt
  );

  let accumulated = '';
  let latestUsage: unknown;
  try {
    for await (const chunk of stream) {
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
  } finally {
    if (latestUsage) {
      reportUsageMetadata(usedModel, latestUsage, onUsage);
    }
  }

  return accumulated.trim();
}
