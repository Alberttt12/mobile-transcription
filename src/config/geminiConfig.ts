import { GoogleGenAI, ThinkingLevel } from '@google/genai';

/**
 * Latest stable (GA) Google Gemini API model defaults verified against
 * Google AI Studio official docs (December 2026).
 */
export const DEFAULT_GEMINI_MODELS = {
  liveTranscribe: 'gemini-transcribe-live-1',
  batchTranscribe: 'gemini-transcribe-1',
  fastText: 'gemini-3.5-flash-lite',
  summaryAndQa: 'gemini-helium',
} as const;

/** Retired model retained read-only so historical localStorage ledgers preserve costs. */
export const LEGACY_TRANSCRIBE_LIVE_MODEL = 'gemini-3.5-transcribe-live' as const;

export const DEFAULT_GEMINI_API_VERSION = 'v1beta' as const;

export interface GeminiModelCatalogEntry {
  label: string;
  inputPerMillionUsd: number;
  outputPerMillionUsd: number;
  legacy?: boolean;
}

/**
 * Official Paid Tier USD / 1M token pricing & display metadata (December 2026).
 * Only official Google Gemini API models are included.
 */
export const KNOWN_GEMINI_MODEL_CATALOG: Readonly<Record<string, GeminiModelCatalogEntry>> = {
  'gemini-transcribe-live-1': {
    label: 'Gemini Transcribe Live 1',
    inputPerMillionUsd: 2.5,
    outputPerMillionUsd: 15.0,
  },
  'gemini-transcribe-1': {
    label: 'Gemini Transcribe 1',
    inputPerMillionUsd: 1.25,
    outputPerMillionUsd: 7.5,
  },
  'gemini-3.5-flash-lite': {
    label: 'Gemini 3.5 Flash-Lite',
    inputPerMillionUsd: 0.3,
    outputPerMillionUsd: 2.5,
  },
  'gemini-helium': {
    label: 'Gemini Helium',
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  },
  'gemini-4-hydrogen': {
    label: 'Gemini 4 Hydrogen',
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
    legacy: true,
  },
  'gemini-4-neon': {
    label: 'Gemini 4 Neon',
    inputPerMillionUsd: 3.0,
    outputPerMillionUsd: 15.0,
  },
  'gemini-3.8-flash': {
    label: 'Gemini 3.8 Flash',
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  },
  'gemini-3.5-transcribe': {
    label: 'Gemini 3.5 Transcribe (舊版)',
    inputPerMillionUsd: 2.0,
    outputPerMillionUsd: 12.0,
    legacy: true,
  },
  'gemini-3.5-transcribe-live': {
    label: 'Gemini 3.5 Transcribe Live (舊版)',
    inputPerMillionUsd: 3.5,
    outputPerMillionUsd: 21.0,
    legacy: true,
  },
};

export interface ResolvedGeminiConfig {
  models: {
    liveTranscribe: string;
    batchTranscribe: string;
    fastText: string;
    summaryAndQa: string;
  };
  apiVersion: string;
  defaultApiKey: string;
}

function readDefaultViteEnv(): Record<string, unknown> | undefined {
  try {
    return (import.meta as unknown as { env?: Record<string, unknown> }).env;
  } catch {
    return undefined;
  }
}

function readEnvString(
  env: Record<string, unknown> | undefined,
  key: string,
  fallback: string
): string {
  const raw = env?.[key];
  if (typeof raw !== 'string') return fallback;
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}

/**
 * Resolves Google Gemini API model IDs and options from Vite environment variables,
 * falling back to verified GA defaults when unset or empty.
 */
export function resolveGeminiConfig(
  env?: Record<string, string | undefined>
): ResolvedGeminiConfig {
  const sourceEnv: Record<string, unknown> | undefined = env ?? readDefaultViteEnv();
  return {
    models: {
      liveTranscribe: readEnvString(
        sourceEnv,
        'VITE_GEMINI_LIVE_TRANSCRIBE_MODEL',
        DEFAULT_GEMINI_MODELS.liveTranscribe
      ),
      batchTranscribe: readEnvString(
        sourceEnv,
        'VITE_GEMINI_BATCH_TRANSCRIBE_MODEL',
        DEFAULT_GEMINI_MODELS.batchTranscribe
      ),
      fastText: readEnvString(
        sourceEnv,
        'VITE_GEMINI_FAST_MODEL',
        DEFAULT_GEMINI_MODELS.fastText
      ),
      summaryAndQa: readEnvString(
        sourceEnv,
        'VITE_GEMINI_SUMMARY_MODEL',
        DEFAULT_GEMINI_MODELS.summaryAndQa
      ),
    },
    apiVersion: readEnvString(
      sourceEnv,
      'VITE_GEMINI_API_VERSION',
      DEFAULT_GEMINI_API_VERSION
    ),
    defaultApiKey: readEnvString(sourceEnv, 'VITE_GEMINI_API_KEY', ''),
  };
}

export const GEMINI_CONFIG: ResolvedGeminiConfig = resolveGeminiConfig();

export const LIVE_TRANSCRIBE_MODEL = GEMINI_CONFIG.models.liveTranscribe;
export const BATCH_TRANSCRIBE_MODEL = GEMINI_CONFIG.models.batchTranscribe;
export const FAST_TEXT_MODEL = GEMINI_CONFIG.models.fastText;
export const SUMMARY_AND_QA_MODEL = GEMINI_CONFIG.models.summaryAndQa;
export const GEMINI_API_VERSION = GEMINI_CONFIG.apiVersion;
export const DEFAULT_ENV_GEMINI_API_KEY = GEMINI_CONFIG.defaultApiKey;

/**
 * Creates a configured GoogleGenAI client targeting the configured Gemini API version.
 * Uses `v1beta` by default because Live API transcription, audioTranscriptionConfig,
 * and Gemini 4 / 3.5 thinkingConfig features rely on v1beta schemas.
 */
export function createGeminiClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    httpOptions: { apiVersion: GEMINI_API_VERSION },
  });
}

const MAX_CACHED_CLIENTS = 4;
const geminiClientCache = new Map<string, GoogleGenAI>();

/**
 * Returns a cached GoogleGenAI client for the given API key (bounded to 4 entries)
 * to avoid repeatedly instantiating SDK clients on every translation, Eco, or summary request.
 */
export function getCachedGeminiClient(apiKey: string): GoogleGenAI {
  const trimmed = apiKey.trim();
  const cacheKey = `${GEMINI_API_VERSION}:${trimmed}`;
  const existing = geminiClientCache.get(cacheKey);
  if (existing) {
    // Refresh insertion order for simple LRU eviction
    geminiClientCache.delete(cacheKey);
    geminiClientCache.set(cacheKey, existing);
    return existing;
  }
  const client = createGeminiClient(trimmed);
  if (geminiClientCache.size >= MAX_CACHED_CLIENTS) {
    const oldestKey = geminiClientCache.keys().next().value;
    if (oldestKey !== undefined) {
      geminiClientCache.delete(oldestKey);
    }
  }
  geminiClientCache.set(cacheKey, client);
  return client;
}

/**
 * `gemini-helium` supports all 5 thinking levels including `ThinkingLevel.MINIMAL`.
 * Gemini 4 models (`gemini-4-*`, including hydrogen/neon/carbon) and `gemini-3.8-flash`
 * reject `ThinkingLevel.MINIMAL` with an error (`low` is their minimum supported level).
 */
export function supportsMinimalThinking(modelId: string): boolean {
  const normalized = modelId.trim();
  return !/^gemini-4-/i.test(normalized) && !/^gemini-3\.8-flash\b/i.test(normalized);
}

/**
 * Picks the lowest latency thinking level supported by the target Gemini model.
 */
export function resolveFastThinkingLevel(modelId: string): ThinkingLevel {
  return supportsMinimalThinking(modelId)
    ? ThinkingLevel.MINIMAL
    : ThinkingLevel.LOW;
}

export function getGeminiModelDisplayName(modelId: string): string {
  return KNOWN_GEMINI_MODEL_CATALOG[modelId]?.label ?? modelId;
}

export function getGeminiModelDefaultPricing(modelId: string): {
  inputPerMillionUsd: number;
  outputPerMillionUsd: number;
} {
  const known = KNOWN_GEMINI_MODEL_CATALOG[modelId];
  if (known) {
    return {
      inputPerMillionUsd: known.inputPerMillionUsd,
      outputPerMillionUsd: known.outputPerMillionUsd,
    };
  }
  return {
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  };
}
