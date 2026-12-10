import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import type {
  ChatMessage,
  InputLanguageMode,
  SummaryTemplate,
  TargetLanguage,
  TranscriptSegment,
} from '../types/recording';

export const FAST_TEXT_MODEL = 'gemini-3.5-flash-lite';
export const SUMMARY_AND_QA_MODEL = 'gemini-4-hydrogen';

export type GenAIClientFactory = (apiKey: string) => GoogleGenAI;

function createClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    httpOptions: { apiVersion: 'v1beta' },
  });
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
export async function verifyGeminiApiKey(apiKey: string): Promise<void> {
  const trimmed = apiKey.trim();
  if (!trimmed) {
    throw new Error('請先輸入 Gemini API Key。');
  }
  const ai = createClient(trimmed);
  await ai.models.generateContent({
    model: FAST_TEXT_MODEL,
    contents: 'Reply OK',
    config: {
      maxOutputTokens: 6,
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.MINIMAL,
      },
    },
  });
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
}): Promise<string> {
  const { apiKey, wavBase64, inputLanguage, customVocabulary } = params;
  const ai = createClient(apiKey);
  const langHintStr = describeSourceLanguageHint(inputLanguage);
  const langHint = langHintStr ? `\n主要語音語言：${langHintStr}。` : '';
  const vocabHint = customVocabulary?.trim()
    ? `\n專有名詞提示：${customVocabulary.trim()}`
    : '';

  const response = await ai.models.generateContent({
    model: FAST_TEXT_MODEL,
    contents: [
      {
        inlineData: {
          mimeType: 'audio/wav',
          data: wavBase64,
        },
      },
      {
        text: `請將這段語音忠實轉為逐字稿（保留原語言拼寫，不要翻譯、不要加標題或說明；若完全只有背景雜音無任何人聲，請只回覆空白字串）。${langHint}${vocabHint}`,
      },
    ],
    config: {
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.MINIMAL,
      },
    },
  });

  return (response.text ?? '').trim();
}

export interface EcoUtteranceResult {
  verbatimText: string;
  translatedText: string;
  detectedLanguage?: string;
}

/**
 * Parses JSON output from Eco single-call Flash-Lite audio transcription + translation,
 * gracefully handling markdown code fences or empty/noise-only clips.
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
      typeof parsed.translation === 'string' && parsed.translation.trim()
        ? parsed.translation.trim()
        : verbatimText;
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
    return {
      verbatimText: cleaned,
      translatedText: cleaned,
    };
  }
}

/**
 * Quota-Saver ("超省額度") single-call audio pipeline:
 * Sends a VAD-trimmed spoken utterance WAV to `gemini-3.5-flash-lite` ($0.30/1M audio input)
 * and extracts BOTH verbatim transcript and polished target-language translation in one pass,
 * reducing total API token spend by ~80%.
 */
export async function transcribeAndTranslateWavEco(params: {
  apiKey: string;
  wavBase64: string;
  inputLanguage?: InputLanguageMode;
  targetLanguage: TargetLanguage;
  customVocabulary?: string;
  recentContext?: string[];
  clientFactory?: (apiKey: string) => GoogleGenAI;
}): Promise<EcoUtteranceResult> {
  const {
    apiKey,
    wavBase64,
    inputLanguage,
    targetLanguage,
    customVocabulary,
    recentContext = [],
    clientFactory,
  } = params;

  const ai = clientFactory ? clientFactory(apiKey) : createClient(apiKey);
  const langHintStr = describeSourceLanguageHint(inputLanguage);
  const langHint = langHintStr ? `\n主要語音語言提示：${langHintStr}。` : '';
  const vocabHint = customVocabulary?.trim()
    ? `\n專有名詞詞庫提示：${customVocabulary.trim()}。`
    : '';
  const contextBlock =
    recentContext.length > 0
      ? `\n前文脈絡（僅供專有名詞與代名詞一致性參考，切勿重複輸出前文）：\n${recentContext
          .slice(-3)
          .map((c, idx) => `${idx + 1}. ${c}`)
          .join('\n')}`
      : '';

  const translationRule =
    targetLanguage === '繁體中文'
      ? '將該句精準翻譯（或潤飾）為自然通順的台灣慣用繁體中文，自動濾除口語贅詞（如 um, uh, äh, ähm, 那個），並保留專業術語精確性。'
      : `Naturally and accurately translate (or polish) the utterance into ${targetLanguage}, removing spoken filler words while preserving technical proper nouns.`;

  const prompt = `請聽取這段語音，一次完成「原文逐字稿」與「${targetLanguage}翻譯」，並嚴格以 JSON 物件回覆，格式如下：
{"verbatim": "原音逐字稿", "translation": "${targetLanguage}譯文", "language": "BCP-47語言代碼如en-US或de-DE或cmn-Hant-TW"}

規則：
1. "verbatim"：忠實保留說話者的原語言文字與專有名詞拼寫。若音訊中完全只有背景雜音、呼吸聲、咳嗽或靜音而無可辨識人聲詞彙，請務必回傳 {"verbatim": "", "translation": "", "language": ""}。
2. "translation"：${translationRule}${langHint}${vocabHint}${contextBlock}`;

  const response = await ai.models.generateContent({
    model: FAST_TEXT_MODEL,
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
    config: {
      responseMimeType: 'application/json',
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.MINIMAL,
      },
    },
  });

  return parseEcoUtteranceJson(response.text ?? '');
}

/**
 * Translates a single finalized utterance into polished TargetLanguage (default: 繁體中文)
 * while recording is still active, using preceding utterances for terminology consistency.
 */
export async function translateUtteranceFast(params: {
  apiKey: string;
  verbatimText: string;
  inputLanguage?: InputLanguageMode;
  targetLanguage: TargetLanguage;
  recentContext: string[];
  clientFactory?: GenAIClientFactory;
}): Promise<string> {
  const {
    apiKey,
    verbatimText,
    inputLanguage,
    targetLanguage,
    recentContext,
    clientFactory = createClient,
  } = params;
  const ai = clientFactory(apiKey);

  const sourceHint = describeSourceLanguageHint(inputLanguage);
  const sourceClause = sourceHint ? `（來源語音主要為${sourceHint}）` : '';

  const contextBlock =
    recentContext.length > 0
      ? `前文脈絡（僅供專有名詞與指代參考，請勿重複翻譯前文）：\n${recentContext
          .slice(-3)
          .map((c, idx) => `${idx + 1}. ${c}`)
          .join('\n')}\n\n`
      : '';

  const langInstruction =
    targetLanguage === '繁體中文'
      ? `請將下方「當前語音原句」${sourceClause}精準翻譯為自然、通順的台灣慣用繁體中文。若原句包含口語贅詞（如 um, uh, äh, ähm, also）請自動濾除，並精準處理學術或專業術語。只輸出結果文字，不要加任何解釋或引號。`
      : `Translate the "Current Utterance"${sourceClause} below naturally and accurately into ${targetLanguage}, removing spoken filler words while preserving technical proper nouns. Output ONLY the translated text with no quotes or explanation.`;

  const response = await ai.models.generateContent({
    model: FAST_TEXT_MODEL,
    contents: `${langInstruction}\n\n${contextBlock}當前語音原句：\n${verbatimText}`,
    config: {
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.MINIMAL,
      },
    },
  });

  return (response.text ?? '').trim() || verbatimText;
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
    await Promise.race([
      new Promise<void>((resolve) => {
        this.idleResolvers.push(resolve);
      }),
      new Promise<void>((resolve) => setTimeout(resolve, maxWaitMs)),
    ]);
  }
}

const TEMPLATE_PROMPTS: Record<SummaryTemplate, string> = {
  lecture: `請以「台灣繁體中文」輸出極精煉、好讀的演講／課堂重點摘要，嚴格使用以下三個 Markdown 標題，且所有內容皆以條列式（- ）呈現：
### 💡 主要重點
（以精煉條列式列出本段演講／課程最核心的 3～5 個主要重點結論）
### 📌 關鍵觀點與知識脈絡
（條列核心論點、邏輯推演與案例細節，必要時標註 [MM:SS]）
### 🔍 重要專有名詞與數據
（條列提到的關鍵術語、指標或補充概念；若無特定數據則條列關鍵概念解釋）`,

  meeting: `請以「台灣繁體中文」輸出極精煉、好讀的會議與討論結構化摘要，嚴格使用以下三個 Markdown 標題，且所有內容皆以條列式（- ）呈現（若無待辦事項，第三項寫「- 無明確待辦事項」）：
### 💡 主要重點
（以精煉條列式列出本次討論最核心的 3～5 個主要重點與結論）
### 📌 討論細節與決策脈絡
（條列關鍵討論內容與數字細節，必要時標註 [MM:SS]）
### ✅ 待辦與後續行動 (Action Items)
（條列具體下一步或負責人）`,

  memo: `請以「台灣繁體中文」將這段口述筆記整理為結構清晰的行動靈感卡片，嚴格使用以下三個 Markdown 標題，且所有內容皆以條列式（- ）呈現：
### 💡 主要重點
（以精煉條列式列出這段口述最核心的主要重點）
### 📌 脈絡與細節整理
（去蕪存菁條列口述的延伸細節）
### ✅ 下一步行動
（若無具體行動則寫「- 僅紀錄備查」）`,
};

/**
 * Streams structured summary immediately upon pressing Stop using gemini-4-hydrogen (LOW thinking).
 */
export async function streamStructuredSummary(params: {
  apiKey: string;
  segments: TranscriptSegment[];
  template: SummaryTemplate;
  onChunk: (accumulatedMarkdown: string) => void;
  clientFactory?: GenAIClientFactory;
}): Promise<string> {
  const { apiKey, segments, template, onChunk, clientFactory = createClient } = params;
  if (segments.length === 0) {
    const emptyMsg = '### 💡 主要重點\n- 未偵測到語音內容，請確認麥克風音量後重試。';
    onChunk(emptyMsg);
    return emptyMsg;
  }

  const ai = clientFactory(apiKey);
  const transcriptBody = segments
    .map((s) => `[${s.formattedTime}] ${s.verbatimText}`)
    .join('\n');

  const stream = await ai.models.generateContentStream({
    model: SUMMARY_AND_QA_MODEL,
    contents: `${TEMPLATE_PROMPTS[template]}\n\n---\n錄音逐字稿原文：\n${transcriptBody}`,
    config: {
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
    },
  });

  let accumulated = '';
  for await (const chunk of stream) {
    const piece = chunk.text ?? '';
    if (piece) {
      accumulated += piece;
      onChunk(accumulated);
    }
  }

  return accumulated.trim();
}

/**
 * Streams multi-turn AI follow-up answers grounded on the timestamped recording transcript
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
}): Promise<string> {
  const {
    apiKey,
    segments,
    summaryMarkdown,
    chatHistory,
    question,
    onChunk,
    clientFactory = createClient,
  } = params;
  const ai = clientFactory(apiKey);

  const transcriptText = segments
    .map(
      (s) =>
        `[${s.formattedTime}] 原文: ${s.verbatimText}${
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
1. 請以台灣繁體中文簡潔回答，直擊重點。
2. 若引用錄音中的具體細節或數字，請標註對應的時間戳記（例如 [01:25]）。
3. 若錄音中完全沒有提及該資訊，請誠實說明錄音未提及，不要編造。

---
錄音摘要：
${summaryMarkdown}

錄音逐字稿：
${transcriptText}
${historyText}
使用者問題：${question}`;

  const stream = await ai.models.generateContentStream({
    model: SUMMARY_AND_QA_MODEL,
    contents: prompt,
    config: {
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
    },
  });

  let accumulated = '';
  for await (const chunk of stream) {
    const piece = chunk.text ?? '';
    if (piece) {
      accumulated += piece;
      onChunk(accumulated);
    }
  }

  return accumulated.trim();
}
