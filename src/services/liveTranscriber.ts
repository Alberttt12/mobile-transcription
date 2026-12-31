import {
  AudioTranscriptionConfigMode,
  EndSensitivity,
  type GoogleGenAI,
  type LiveServerMessage,
  Modality,
  type Session,
  StartSensitivity,
} from '@google/genai';
import { LIVE_TRANSCRIBE_MODEL, getCachedGeminiClient } from '../config/geminiConfig';
import type { ApiTokenUsageDelta } from '../types/usage';
import { logInterimCommit, logLiveEvent } from './debugLogger';
import { extractGenerateContentUsage } from './usageMonitor';

export { LIVE_TRANSCRIBE_MODEL };

export interface LiveTranscriberCallbacks {
  onSetupReady: () => void;
  onInterimTranscript: (text: string) => void;
  onFinalSegment: (
    text: string,
    languageCode?: string,
    utteranceStartAtMs?: number
  ) => void;
  onStatusNotice?: (notice: string) => void;
  onReconnected?: () => void;
  onUsage?: (delta: ApiTokenUsageDelta) => void;
  onError: (err: Error) => void;
}

export interface LiveTranscriberOptions {
  apiKey: string;
  languageCodes?: string[];
  customVocabulary?: string[];
  callbacks: LiveTranscriberCallbacks;
  /** Injectable client factory for unit testing */
  clientFactory?: (apiKey: string) => GoogleGenAI;
  /** Override 9m15s proactive socket rotation interval for testing */
  rotateIntervalMs?: number;
  /** Soft natural-boundary rotation window before rotateIntervalMs (default: 35s when interval >= 120s) */
  rotateSoftWindowMs?: number;
  /** Override final flush max wait timeout (ms) for testing */
  finalFlushMaxWaitMs?: number;
  /** Soft punctuation cadence flush threshold (ms, default: 10000) */
  softPunctuationFlushMs?: number;
  /** Soft micro-breath cadence flush threshold (ms, default: 14000) */
  softBreathFlushMs?: number;
  /** Hard continuous speech cadence flush threshold (ms, default: 20000) */
  hardUtteranceFlushMs?: number;
  /** Brief audio hold window after cadence audioStreamEnd (ms, default: 150) */
  cadenceHoldMs?: number;
  /** Cooldown between consecutive cadence flushes (ms, default: 5000) */
  cadenceCooldownMs?: number;
  /** Maximum reconnect attempts during hot-swap or drop recovery (default: 3) */
  maxReconnectAttempts?: number;
  /** Base delay (ms) for exponential backoff during reconnect (default: 500) */
  reconnectBaseDelayMs?: number;
}

interface RawTranscriptionWire {
  text?: string;
  languageCode?: string;
  language_code?: string;
}

interface RawServerContentWire {
  interimInputTranscription?: RawTranscriptionWire;
  interim_input_transcription?: RawTranscriptionWire;
  inputTranscription?: RawTranscriptionWire;
  input_transcription?: RawTranscriptionWire;
  turnComplete?: boolean;
  turn_complete?: boolean;
  generationComplete?: boolean;
  generation_complete?: boolean;
}

export const MAX_CUSTOM_VOCABULARY_TERMS = 1000;
// Gemini Transcribe Live 1 sessions last up to 10 minutes; proactively hot-swap at 9m15s with zero audio drop
const DEFAULT_ROTATE_INTERVAL_MS = 9.25 * 60 * 1000;
const DEFAULT_FINAL_FLUSH_MAX_WAIT_MS = 1400;
const QUIET_SETTLE_AFTER_EVENT_MS = 180;
// Official Gemini Live audio rate: 16kHz 16-bit mono PCM = 32,000 bytes/sec => 25 audio tokens/sec
const PCM_BYTES_PER_SECOND = 32_000;
const LIVE_AUDIO_TOKENS_PER_SECOND = 25;

function estimateBase64ByteLength(base64: string): number {
  const compact = base64.replace(/\s+/g, '');
  if (!compact) return 0;
  const padding = compact.endsWith('==') ? 2 : compact.endsWith('=') ? 1 : 0;
  return Math.max(0, Math.floor((compact.length * 3) / 4) - padding);
}

function estimateTranscriptTokens(text: string): number {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  let cjkCount = 0;
  let otherCount = 0;
  for (const ch of trimmed) {
    const cp = ch.codePointAt(0) ?? 0;
    if (
      (cp >= 0x4e00 && cp <= 0x9fff) ||
      (cp >= 0x3400 && cp <= 0x4dbf) ||
      (cp >= 0x3040 && cp <= 0x30ff) ||
      (cp >= 0xac00 && cp <= 0xd7af)
    ) {
      cjkCount++;
    } else {
      otherCount++;
    }
  }
  return Math.max(1, cjkCount * 1.5 + otherCount * 0.25);
}

/**
 * Per-WebSocket usage tracker that prefers server-reported `usageMetadata`
 * (monotonically handling cumulative or per-turn readings) and falls back
 * to PCM 25 tokens/sec estimation until official metadata arrives.
 */
export class LiveSocketUsageTracker {
  private readonly onUsage?: (delta: ApiTokenUsageDelta) => void;
  private sessionOpenedRecorded = false;
  private sentAudioBytes = 0;
  private chunksSinceEmit = 0;
  private estimatedOutputTokens = 0;
  private sawServerUsage = false;
  private lastServerInput = 0;
  private lastServerOutput = 0;
  private serverTotalInput = 0;
  private serverTotalOutput = 0;
  private creditedInput = 0;
  private creditedOutput = 0;

  constructor(onUsage?: (delta: ApiTokenUsageDelta) => void) {
    this.onUsage = onUsage;
  }

  private emit(delta: ApiTokenUsageDelta): void {
    this.onUsage?.(delta);
  }

  recordSessionOpened(): void {
    if (this.sessionOpenedRecorded) return;
    this.sessionOpenedRecorded = true;
    this.emit({
      model: LIVE_TRANSCRIBE_MODEL,
      inputTokens: 0,
      outputTokens: 0,
      requestDelta: 1,
    });
  }

  recordPcmChunk(base64Pcm: string): void {
    const byteLength = estimateBase64ByteLength(base64Pcm);
    if (byteLength <= 0) return;
    this.sentAudioBytes += byteLength;
    this.chunksSinceEmit++;
    if (!this.sawServerUsage && this.chunksSinceEmit >= 10) {
      this.emitFallbackDelta();
    }
  }

  recordFinalTranscript(text: string): void {
    const est = estimateTranscriptTokens(text);
    if (est <= 0) return;
    this.estimatedOutputTokens += est;
    if (!this.sawServerUsage) {
      this.emitFallbackDelta();
    }
  }

  recordServerUsage(rawUsage: unknown): void {
    const parsed = extractGenerateContentUsage(rawUsage);
    if (!parsed) return;
    const { inputTokens: inCount, outputTokens: outCount } = parsed;

    if (!this.sawServerUsage) {
      this.sawServerUsage = true;
      this.serverTotalInput = inCount;
      this.serverTotalOutput = outCount;
    } else {
      const stepIn =
        inCount >= this.lastServerInput ? inCount - this.lastServerInput : inCount;
      const stepOut =
        outCount >= this.lastServerOutput ? outCount - this.lastServerOutput : outCount;
      this.serverTotalInput += stepIn;
      this.serverTotalOutput += stepOut;
    }

    this.lastServerInput = inCount;
    this.lastServerOutput = outCount;

    const deltaIn = Math.max(0, this.serverTotalInput - this.creditedInput);
    const deltaOut = Math.max(0, this.serverTotalOutput - this.creditedOutput);
    if (deltaIn === 0 && deltaOut === 0) return;

    this.creditedInput += deltaIn;
    this.creditedOutput += deltaOut;
    this.emit({
      model: LIVE_TRANSCRIBE_MODEL,
      inputTokens: deltaIn,
      outputTokens: deltaOut,
      isEstimated: false,
    });
  }

  flush(): void {
    if (!this.sawServerUsage) {
      this.emitFallbackDelta();
    }
  }

  private emitFallbackDelta(): void {
    this.chunksSinceEmit = 0;
    const estIn = Math.round(
      (this.sentAudioBytes / PCM_BYTES_PER_SECOND) * LIVE_AUDIO_TOKENS_PER_SECOND
    );
    const estOut = Math.round(this.estimatedOutputTokens);

    const deltaIn = Math.max(0, estIn - this.creditedInput);
    const deltaOut = Math.max(0, estOut - this.creditedOutput);
    if (deltaIn === 0 && deltaOut === 0) return;

    this.creditedInput += deltaIn;
    this.creditedOutput += deltaOut;
    this.emit({
      model: LIVE_TRANSCRIBE_MODEL,
      inputTokens: deltaIn,
      outputTokens: deltaOut,
      isEstimated: true,
    });
  }
}

const DEFAULT_SOFT_PUNCTUATION_FLUSH_MS = 10_000;
const DEFAULT_SOFT_BREATH_FLUSH_MS = 14_000;
const DEFAULT_HARD_UTTERANCE_FLUSH_MS = 20_000;
const DEFAULT_CADENCE_HOLD_MS = 150;
const DEFAULT_CADENCE_COOLDOWN_MS = 5_000;
const DEFAULT_MAX_RECONNECT_ATTEMPTS = 5;
const DEFAULT_RECONNECT_BASE_DELAY_MS = 500;
const DEFAULT_ROTATE_SOFT_WINDOW_MS = 35_000;
const MAX_PENDING_ROTATION_CHUNKS = 150;
const SENTENCE_END_REGEX = /[.!?。？！]["'”’」』]?\s*$/;
const NON_SPEECH_HALLUCINATION_RE =
  /^(?:\[(?:silence|noise|inaudible|music|applause|laughter|靜音|無聲|雜音|音樂)\]|\((?:silence|noise|inaudible|music|applause|laughter|靜音|無聲|雜音|音樂)\)|\.{2,}|…+)$/i;

export class GeminiLiveTranscriber {
  private readonly ai: GoogleGenAI;
  private readonly languageCodes: string[];
  private readonly customVocabulary: string[];
  private readonly callbacks: LiveTranscriberCallbacks;
  private readonly rotateIntervalMs: number;
  private readonly rotateSoftWindowMs: number;
  private readonly finalFlushMaxWaitMs: number;
  private readonly softPunctuationFlushMs: number;
  private readonly softBreathFlushMs: number;
  private readonly hardUtteranceFlushMs: number;
  private readonly cadenceHoldMs: number;
  private readonly cadenceCooldownMs: number;
  private readonly maxReconnectAttempts: number;
  private readonly reconnectBaseDelayMs: number;

  private activeSession: Session | null = null;
  private activeUsageTracker: LiveSocketUsageTracker | null = null;
  private isActiveSetupComplete = false;
  private isStopping = false;
  private isPaused = false;
  private needsReconnectOnResume = false;
  private isRotating = false;
  private hasUnflushedAudio = false;
  private latestInterimText = '';
  private lastFinalizedText = '';
  private retiringInterimText = '';
  private retiringUtteranceStartAtMs: number | null = null;
  private retiringSessionFinalized = false;
  private rotationSoftTimer: ReturnType<typeof setTimeout> | null = null;
  private rotationTimer: ReturnType<typeof setTimeout> | null = null;
  private isRotationPending = false;
  private pendingRotationChunks: string[] = [];

  private utteranceStartAtMs: number | null = null;
  private activeSpeechChunks = 0;
  private breathDipChunks = 0;
  private speechPeakEmaRms = 0.12;
  private lastCadenceFlushAtMs = 0;
  private isCadenceHolding = false;
  private pendingCadenceChunks: string[] = [];
  private cadenceHoldTimer: ReturnType<typeof setTimeout> | null = null;

  private flushSignalCallback: (() => void) | null = null;
  private cancelPendingConnect: (() => void) | null = null;
  private cancelReconnectDelay: (() => void) | null = null;
  private retiringDrainTimer: ReturnType<typeof setTimeout> | null = null;
  private retiringSession: Session | null = null;
  private consecutiveSendErrors = 0;

  constructor(options: LiveTranscriberOptions) {
    const factory = options.clientFactory ?? getCachedGeminiClient;
    this.ai = factory(options.apiKey);
    this.languageCodes = (options.languageCodes ?? [])
      .map((code) => code.trim())
      .filter(Boolean);
    this.customVocabulary = (options.customVocabulary ?? [])
      .map((term) => term.trim())
      .filter(Boolean)
      .slice(0, MAX_CUSTOM_VOCABULARY_TERMS);
    this.callbacks = options.callbacks;
    this.rotateIntervalMs = options.rotateIntervalMs ?? DEFAULT_ROTATE_INTERVAL_MS;
    this.rotateSoftWindowMs =
      options.rotateSoftWindowMs !== undefined
        ? Math.max(0, options.rotateSoftWindowMs)
        : this.rotateIntervalMs >= 120_000
        ? DEFAULT_ROTATE_SOFT_WINDOW_MS
        : 0;
    this.finalFlushMaxWaitMs =
      options.finalFlushMaxWaitMs ?? DEFAULT_FINAL_FLUSH_MAX_WAIT_MS;
    this.softPunctuationFlushMs =
      options.softPunctuationFlushMs ?? DEFAULT_SOFT_PUNCTUATION_FLUSH_MS;
    this.softBreathFlushMs =
      options.softBreathFlushMs ?? DEFAULT_SOFT_BREATH_FLUSH_MS;
    this.hardUtteranceFlushMs =
      options.hardUtteranceFlushMs ?? DEFAULT_HARD_UTTERANCE_FLUSH_MS;
    this.cadenceHoldMs = options.cadenceHoldMs ?? DEFAULT_CADENCE_HOLD_MS;
    this.cadenceCooldownMs =
      options.cadenceCooldownMs ?? DEFAULT_CADENCE_COOLDOWN_MS;
    this.maxReconnectAttempts = Math.max(
      1,
      options.maxReconnectAttempts ?? DEFAULT_MAX_RECONNECT_ATTEMPTS
    );
    this.reconnectBaseDelayMs = Math.max(
      0,
      options.reconnectBaseDelayMs ?? DEFAULT_RECONNECT_BASE_DELAY_MS
    );
  }

  /**
   * Opens the Gemini Live WebSocket and resolves strictly AFTER both `session` is returned
   * AND `setupComplete` has been received (compatible whether the SDK fires `onmessage(setupComplete)`
   * synchronously before resolving `connect()` or asynchronously after).
   */
  async connect(): Promise<void> {
    this.isStopping = false;
    this.isPaused = false;
    this.needsReconnectOnResume = false;
    this.consecutiveSendErrors = 0;
    let opened: {
      session: Session;
      usageTracker: LiveSocketUsageTracker;
      isClosed: () => boolean;
      getCloseReason: () => string;
    };
    try {
      opened = await this.openConfiguredSession();
    } catch (err) {
      if (this.isStopping && err instanceof Error && err.name === 'AbortError') {
        return;
      }
      throw err;
    }

    if (this.isStopping) {
      try {
        opened.session.close();
      } catch {
        // Ignore close error on cancelled session
      }
      return;
    }

    if (opened.isClosed()) {
      const reason = opened.getCloseReason() ? ` (${opened.getCloseReason()})` : '';
      throw new Error(`Gemini Live 連線於就緒後立即關閉${reason}，請檢查網路或 API Key。`);
    }

    this.activeSession = opened.session;
    this.activeUsageTracker = opened.usageTracker;
    this.isActiveSetupComplete = true;
    this.scheduleProactiveRotation();
    this.callbacks.onSetupReady();
  }

  private openConfiguredSession(): Promise<{
    session: Session;
    usageTracker: LiveSocketUsageTracker;
    isClosed: () => boolean;
    getCloseReason: () => string;
  }> {
    return new Promise<{
      session: Session;
      usageTracker: LiveSocketUsageTracker;
      isClosed: () => boolean;
      getCloseReason: () => string;
    }>(
      (resolve, reject) => {
        if (this.isStopping) {
          const abortErr = new Error('Gemini Live 連線已取消');
          abortErr.name = 'AbortError';
          reject(abortErr);
          return;
        }

        let settled = false;
        let gotSetupComplete = false;
        let closedAfterSetup = false;
        let closeReason = '';
        let openedSession: Session | null = null;
        const socketTracker = new LiveSocketUsageTracker(this.callbacks.onUsage);

        const cleanupCancel = () => {
          if (this.cancelPendingConnect === abortConnect) {
            this.cancelPendingConnect = null;
          }
        };

        const setupTimeout = setTimeout(() => {
          if (!settled) {
            settled = true;
            cleanupCancel();
            if (openedSession) {
              try {
                openedSession.close();
              } catch {
                // Ignore close error on timed-out socket
              }
              openedSession = null;
            }
            reject(new Error('Gemini Live WebSocket 握手逾時，請檢查網路或 API Key。'));
          }
        }, 8000);

        const abortConnect = () => {
          if (settled) return;
          settled = true;
          clearTimeout(setupTimeout);
          cleanupCancel();
          if (openedSession) {
            try {
              openedSession.close();
            } catch {
              // Ignore close error on aborted socket
            }
            openedSession = null;
          }
          const abortErr = new Error('Gemini Live 連線已取消');
          abortErr.name = 'AbortError';
          reject(abortErr);
        };

        this.cancelPendingConnect = abortConnect;

        const tryResolveIfReady = () => {
          if (settled || !openedSession) return;
          if (this.isStopping) {
            abortConnect();
            return;
          }
          const sessionHasSetup = Boolean(
            (openedSession as unknown as { setupComplete?: unknown }).setupComplete
          );
          if (gotSetupComplete || sessionHasSetup) {
            settled = true;
            clearTimeout(setupTimeout);
            cleanupCancel();
            socketTracker.recordSessionOpened();
            resolve({
              session: openedSession,
              usageTracker: socketTracker,
              isClosed: () => closedAfterSetup,
              getCloseReason: () => closeReason,
            });
          }
        };

        this.ai.live
          .connect({
            model: LIVE_TRANSCRIBE_MODEL,
            config: {
              responseModalities: [Modality.TEXT],
              realtimeInputConfig: {
                automaticActivityDetection: {
                  startOfSpeechSensitivity: StartSensitivity.START_SENSITIVITY_HIGH,
                  endOfSpeechSensitivity: EndSensitivity.END_SENSITIVITY_LOW,
                  prefixPaddingMs: 300,
                  silenceDurationMs: 1200,
                },
              },
              inputAudioTranscription: {
                mode: AudioTranscriptionConfigMode.VERBATIM,
                ...(this.languageCodes.length > 0
                  ? { languageCodes: this.languageCodes }
                  : {}),
                ...(this.customVocabulary.length > 0
                  ? { customVocabulary: this.customVocabulary }
                  : {}),
              },
            },
            callbacks: {
              onopen: () => {
                // Wait for server setupComplete before sending audio chunks
              },
              onmessage: (msg: LiveServerMessage) => {
                if (settled && this.isStopping && !this.flushSignalCallback) {
                  return;
                }
                const rawMsg = msg as unknown as Record<string, unknown>;
                if (msg.setupComplete || rawMsg['setup_complete']) {
                  gotSetupComplete = true;
                  tryResolveIfReady();
                }
                this.handleServerMessage(msg, socketTracker, openedSession);
              },
              onerror: (errEv: ErrorEvent) => {
                const message =
                  errEv?.message ||
                  'Gemini Live 串流連線發生錯誤，請確認 API Key 是否有效。';
                if (!settled) {
                  settled = true;
                  clearTimeout(setupTimeout);
                  cleanupCancel();
                  if (openedSession) {
                    try {
                      openedSession.close();
                    } catch {
                      // Ignore close error
                    }
                    openedSession = null;
                  }
                  reject(new Error(message));
                  return;
                }
                if (!this.isStopping && this.activeSession === openedSession) {
                  if (this.isPaused) {
                    this.needsReconnectOnResume = true;
                  } else {
                    this.callbacks.onError(new Error(message));
                  }
                }
              },
              onclose: (closeEv?: CloseEvent) => {
                if (!settled) {
                  settled = true;
                  clearTimeout(setupTimeout);
                  cleanupCancel();
                  const reason = closeEv?.reason ? ` (${closeEv.reason})` : '';
                  reject(
                    new Error(`Gemini Live 連線於初始化完成前關閉${reason}，請檢查 API Key 權限。`)
                  );
                  return;
                }
                if (this.activeSession !== openedSession) {
                  closedAfterSetup = true;
                  closeReason = closeEv?.reason ?? '';
                  return;
                }
                // Unexpected mid-recording drop on long calls: seamlessly recover (defer if manually paused)
                if (
                  !this.isStopping &&
                  !this.isRotating &&
                  this.activeSession === openedSession
                ) {
                  if (this.isPaused) {
                    socketTracker.flush();
                    this.activeSession = null;
                    this.isActiveSetupComplete = false;
                    this.needsReconnectOnResume = true;
                    return;
                  }
                  void this.hotSwapSession('偵測到連線重置，正在無縫續連⋯', true);
                }
              },
            },
          })
          .then((session) => {
            if (settled || this.isStopping) {
              try {
                session.close();
              } catch {
                // Ignore close error on late-resolved cancelled or timed-out socket
              }
              return;
            }
            openedSession = session;
            tryResolveIfReady();
          })
          .catch((err: unknown) => {
            if (!settled) {
              settled = true;
              clearTimeout(setupTimeout);
              cleanupCancel();
              reject(err instanceof Error ? err : new Error(String(err)));
            }
          });
      }
    );
  }

  private handleServerMessage(
    msg: LiveServerMessage,
    socketTracker: LiveSocketUsageTracker,
    sourceSession: Session | null
  ): void {
    if (this.isStopping && !this.flushSignalCallback) {
      return;
    }

    const rawMsg = msg as unknown as Record<string, unknown>;
    const rawUsage = msg.usageMetadata ?? rawMsg['usage_metadata'];
    if (rawUsage) {
      socketTracker.recordServerUsage(rawUsage);
    }

    if ((msg.goAway || rawMsg['go_away']) && !this.isStopping && !this.isRotating) {
      if (this.isPaused) {
        this.needsReconnectOnResume = true;
      } else {
        logLiveEvent('goAway received, rotating session');
        void this.hotSwapSession('長會議滿 10 分鐘自動無縫切換通道⋯', false);
      }
    }

    const content = (msg.serverContent ??
      rawMsg['server_content']) as RawServerContentWire | undefined;
    if (!content) return;

    const isFromRetiring =
      this.retiringSession !== null && sourceSession === this.retiringSession;

    const interimObj =
      content.interimInputTranscription ?? content.interim_input_transcription;
    if (interimObj?.text !== undefined) {
      const interim = interimObj.text.trim();
      if (interim) {
        if (isFromRetiring) {
          this.retiringInterimText = interim;
        } else {
          this.latestInterimText = interim;
          const now = Date.now();
          if (this.utteranceStartAtMs === null) {
            this.utteranceStartAtMs = now;
          }
          this.callbacks.onInterimTranscript(interim);
          this.maybeTriggerCadenceFlush(now);
        }
      }
    }

    const finalObj = content.inputTranscription ?? content.input_transcription;
    if (finalObj?.text !== undefined) {
      const finalized = finalObj.text.trim();
      const langCode = finalObj.languageCode ?? finalObj.language_code;

      if (isFromRetiring) {
        this.retiringSessionFinalized = true;
        const prevInterimChars = this.retiringInterimText.length;
        const retiringStartAtMs = this.retiringUtteranceStartAtMs ?? undefined;
        this.retiringInterimText = '';
        this.retiringUtteranceStartAtMs = null;
        if (this.retiringDrainTimer) {
          clearTimeout(this.retiringDrainTimer);
          this.retiringDrainTimer = null;
        }
        if (this.retiringSession === sourceSession) {
          this.retiringSession = null;
        }
        if (finalized) {
          this.emitFinalizedText(
            finalized,
            langCode,
            'server-final',
            socketTracker,
            prevInterimChars,
            retiringStartAtMs
          );
        }
        socketTracker.flush();
        if (sourceSession) {
          try {
            sourceSession.close();
          } catch {
            // Ignore close error on drained retiring socket
          }
        }
        return;
      }

      const prevInterimChars = this.latestInterimText.length;
      const segmentStartAtMs = this.utteranceStartAtMs ?? undefined;
      this.latestInterimText = '';
      this.resetUtteranceCadence();
      this.releaseCadenceHold();
      if (
        this.pendingCadenceChunks.length === 0 &&
        this.pendingRotationChunks.length === 0
      ) {
        this.hasUnflushedAudio = false;
      }
      this.callbacks.onInterimTranscript('');
      if (finalized) {
        this.emitFinalizedText(
          finalized,
          langCode,
          'server-final',
          socketTracker,
          prevInterimChars,
          segmentStartAtMs
        );
      }
      this.flushSignalCallback?.();
      if (this.isRotationPending && !this.isStopping && !this.isRotating) {
        this.isRotationPending = false;
        void this.hotSwapSession('長錄音自動無縫續連中⋯', false);
      }
    } else if (
      !isFromRetiring &&
      (content.turnComplete ||
        content.turn_complete ||
        content.generationComplete ||
        content.generation_complete)
    ) {
      this.flushSignalCallback?.();
    }
  }

  private clearRotationTimers(): void {
    this.isRotationPending = false;
    if (this.rotationSoftTimer) {
      clearTimeout(this.rotationSoftTimer);
      this.rotationSoftTimer = null;
    }
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
      this.rotationTimer = null;
    }
  }

  private scheduleProactiveRotation(): void {
    this.clearRotationTimers();
    if (
      this.rotateSoftWindowMs > 0 &&
      this.rotateIntervalMs > this.rotateSoftWindowMs
    ) {
      const softDelay = this.rotateIntervalMs - this.rotateSoftWindowMs;
      this.rotationSoftTimer = setTimeout(() => {
        this.rotationSoftTimer = null;
        if (this.isStopping || this.isRotating || this.isPaused) return;
        if (!this.latestInterimText && this.utteranceStartAtMs === null) {
          void this.hotSwapSession('長錄音自動無縫續連中⋯', false);
        } else {
          this.isRotationPending = true;
        }
      }, softDelay);
    }
    this.rotationTimer = setTimeout(() => {
      this.rotationTimer = null;
      this.isRotationPending = false;
      if (!this.isStopping && !this.isPaused) {
        void this.hotSwapSession('長錄音自動無縫續連中⋯', false);
      }
    }, this.rotateIntervalMs);
  }

  private waitReconnectDelay(ms: number): Promise<boolean> {
    if (this.isStopping) return Promise.resolve(false);
    if (ms <= 0) return Promise.resolve(true);
    return new Promise<boolean>((resolve) => {
      let settled = false;
      const cleanup = () => {
        clearTimeout(timer);
        if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
          window.removeEventListener('online', onOnline);
        }
        if (this.cancelReconnectDelay === cancel) {
          this.cancelReconnectDelay = null;
        }
      };
      const cancel = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(false);
      };
      const onOnline = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(!this.isStopping);
      };
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(!this.isStopping);
      }, ms);
      if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
        window.addEventListener('online', onOnline, { once: true });
      }
      this.cancelReconnectDelay = cancel;
    });
  }

  /**
   * Pre-connects a fresh Live WebSocket in the background before the 10-minute session cap,
   * swaps the audio stream atomically, and drains the retiring socket so zero words are lost.
   */
  private async hotSwapSession(
    notice: string,
    isUnexpectedDrop = false
  ): Promise<void> {
    if (this.isRotating || this.isStopping || this.isPaused) return;
    this.isRotating = true;
    this.clearRotationTimers();
    this.callbacks.onStatusNotice?.(notice);

    if (this.cadenceHoldTimer) {
      clearTimeout(this.cadenceHoldTimer);
      this.cadenceHoldTimer = null;
    }
    this.isCadenceHolding = false;
    while (this.pendingCadenceChunks.length > 0) {
      const held = this.pendingCadenceChunks.shift();
      if (held && this.pendingRotationChunks.length < MAX_PENDING_ROTATION_CHUNKS) {
        this.pendingRotationChunks.push(held);
      }
    }
    this.activeSpeechChunks = 0;
    this.breathDipChunks = 0;

    const retiringSession = this.activeSession;
    const retiringTracker = this.activeUsageTracker;

    if (isUnexpectedDrop) {
      logLiveEvent('unexpected drop detected, flushing pending interim before reconnect');
      this.promoteRemainingInterim('reconnect-flush');
      this.resetUtteranceCadence();
      this.activeSession = null;
      this.isActiveSetupComplete = false;
    }

    try {
      for (let attempt = 1; attempt <= this.maxReconnectAttempts; attempt++) {
        if (this.isStopping || this.isPaused) {
          if (this.isPaused) this.needsReconnectOnResume = true;
          return;
        }
        if (attempt > 1) {
          this.callbacks.onStatusNotice?.(
            `${notice}（第 ${attempt}/${this.maxReconnectAttempts} 次重試）`
          );
        }

        try {
          const {
            session: nextSession,
            usageTracker: nextTracker,
            isClosed,
            getCloseReason,
          } = await this.openConfiguredSession();

          if (this.isStopping || this.isPaused) {
            try {
              nextSession.close();
            } catch {
              // Ignore close error on cancelled hot-swap
            }
            if (this.isPaused) this.needsReconnectOnResume = true;
            return;
          }

          if (isClosed()) {
            const reason = getCloseReason() ? ` (${getCloseReason()})` : '';
            throw new Error(`Gemini Live 連線於就緒後立即關閉${reason}`);
          }

          if (!isUnexpectedDrop && retiringSession) {
            this.retiringInterimText = this.latestInterimText.trim();
            this.retiringUtteranceStartAtMs = this.utteranceStartAtMs;
            this.retiringSessionFinalized = false;
            this.latestInterimText = '';
            this.resetUtteranceCadence();
            this.callbacks.onInterimTranscript('');
          }

          this.consecutiveSendErrors = 0;
          this.activeSession = nextSession;
          this.activeUsageTracker = nextTracker;
          this.isActiveSetupComplete = true;

          while (this.pendingRotationChunks.length > 0) {
            const buffered = this.pendingRotationChunks.shift();
            if (buffered) {
              this.writeAudioChunk(buffered);
            }
          }

          if (!isUnexpectedDrop && retiringSession) {
            this.retiringSession = retiringSession;
            try {
              retiringSession.sendRealtimeInput({ audioStreamEnd: true });
              this.retiringDrainTimer = setTimeout(() => {
                this.retiringDrainTimer = null;
                if (this.retiringSession === retiringSession) {
                  this.retiringSession = null;
                }
                const leftover = this.retiringInterimText.trim();
                const retiringStartAtMs =
                  this.retiringUtteranceStartAtMs ?? undefined;
                const alreadyFinalized = this.retiringSessionFinalized;
                this.retiringInterimText = '';
                this.retiringUtteranceStartAtMs = null;
                this.retiringSessionFinalized = false;
                if (!alreadyFinalized && leftover) {
                  this.emitFinalizedText(
                    leftover,
                    undefined,
                    'rotation-drain',
                    retiringTracker,
                    leftover.length,
                    retiringStartAtMs
                  );
                }
                retiringTracker?.flush();
                try {
                  retiringSession.close();
                } catch {
                  // Ignore close error on retiring socket
                }
              }, 1400);
            } catch {
              if (this.retiringSession === retiringSession) {
                this.retiringSession = null;
              }
              const leftover = this.retiringInterimText.trim();
              const retiringStartAtMs =
                this.retiringUtteranceStartAtMs ?? undefined;
              const alreadyFinalized = this.retiringSessionFinalized;
              this.retiringInterimText = '';
              this.retiringUtteranceStartAtMs = null;
              this.retiringSessionFinalized = false;
              if (!alreadyFinalized && leftover) {
                this.emitFinalizedText(
                  leftover,
                  undefined,
                  'rotation-drain',
                  retiringTracker,
                  leftover.length,
                  retiringStartAtMs
                );
              }
              retiringTracker?.flush();
            }
          } else {
            retiringTracker?.flush();
            if (isUnexpectedDrop && retiringSession) {
              try {
                retiringSession.close();
              } catch {
                // Ignore close error on dropped socket
              }
            }
          }

          this.scheduleProactiveRotation();
          this.callbacks.onStatusNotice?.('');
          this.callbacks.onReconnected?.();
          return;
        } catch {
          if (this.isStopping) return;
          if (attempt < this.maxReconnectAttempts) {
            const delayMs = Math.min(
              5_000,
              this.reconnectBaseDelayMs * 2 ** (attempt - 1)
            );
            const shouldContinue = await this.waitReconnectDelay(delayMs);
            if (!shouldContinue) return;
          }
        }
      }

      if (!this.isStopping && !this.isPaused) {
        this.promoteRemainingInterim('reconnect-exhausted');
        this.resetUtteranceCadence();
        this.activeSession = null;
        this.isActiveSetupComplete = false;
        retiringTracker?.flush();
        this.callbacks.onStatusNotice?.('串流連線已中斷（可停止以保留已轉錄內容）');
        this.callbacks.onError(
          new Error('Gemini Live 連線中斷且自動重連失敗，請檢查網路後停止並重新錄音。')
        );
      } else if (this.isPaused) {
        this.needsReconnectOnResume = true;
      }
    } finally {
      this.isRotating = false;
    }
  }

  private writeAudioChunk(base64Pcm: string): void {
    this.hasUnflushedAudio = true;
    if (!this.activeSession || !this.isActiveSetupComplete) {
      if (this.pendingRotationChunks.length < MAX_PENDING_ROTATION_CHUNKS) {
        this.pendingRotationChunks.push(base64Pcm);
      }
      return;
    }

    try {
      this.activeSession.sendRealtimeInput({
        audio: {
          data: base64Pcm,
          mimeType: 'audio/pcm;rate=16000',
        },
      });
      this.consecutiveSendErrors = 0;
      this.activeUsageTracker?.recordPcmChunk(base64Pcm);
    } catch {
      if (this.pendingRotationChunks.length < MAX_PENDING_ROTATION_CHUNKS) {
        this.pendingRotationChunks.push(base64Pcm);
      }
      this.consecutiveSendErrors++;
      if (
        this.consecutiveSendErrors >= 3 &&
        !this.isStopping &&
        !this.isRotating &&
        !this.isPaused
      ) {
        this.consecutiveSendErrors = 0;
        void this.hotSwapSession('偵測到串流傳送異常，正在自動重連⋯', true);
      }
    }
  }

  private resetUtteranceCadence(): void {
    this.utteranceStartAtMs = null;
    this.activeSpeechChunks = 0;
    this.breathDipChunks = 0;
  }

  private releaseCadenceHold(): void {
    if (this.cadenceHoldTimer) {
      clearTimeout(this.cadenceHoldTimer);
      this.cadenceHoldTimer = null;
    }
    this.isCadenceHolding = false;
    while (this.pendingCadenceChunks.length > 0) {
      const buffered = this.pendingCadenceChunks.shift();
      if (buffered) {
        this.writeAudioChunk(buffered);
      }
    }
  }

  private maybeTriggerCadenceFlush(now: number): void {
    if (
      this.utteranceStartAtMs === null ||
      this.isStopping ||
      this.isRotating ||
      this.isCadenceHolding ||
      !this.activeSession ||
      !this.isActiveSetupComplete
    ) {
      return;
    }

    if (
      this.breathDipChunks >= 10 &&
      this.activeSpeechChunks < 5 &&
      this.latestInterimText.length === 0
    ) {
      this.resetUtteranceCadence();
      return;
    }

    if (now - this.lastCadenceFlushAtMs < this.cadenceCooldownMs) {
      return;
    }

    if (this.latestInterimText.length === 0 && this.activeSpeechChunks < 15) {
      return;
    }

    const elapsed = now - this.utteranceStartAtMs;
    const hitSentenceBoundary =
      elapsed >= this.softPunctuationFlushMs &&
      this.latestInterimText.length >= 30 &&
      SENTENCE_END_REGEX.test(this.latestInterimText);
    const hitMicroBreath =
      elapsed >= this.softBreathFlushMs && this.breathDipChunks >= 4;
    const hitHardCap = elapsed >= this.hardUtteranceFlushMs;

    if (hitSentenceBoundary || hitMicroBreath || hitHardCap) {
      const reason = hitSentenceBoundary
        ? 'sentence'
        : hitMicroBreath
        ? 'breath'
        : 'hard-cap';
      logLiveEvent('cadence flush triggered', {
        reason,
        elapsedMs: elapsed,
        interimChars: this.latestInterimText.length,
      });
      this.triggerCadenceFlush(now);
    }
  }

  private triggerCadenceFlush(now: number): void {
    if (!this.activeSession || !this.isActiveSetupComplete) return;
    try {
      this.activeSession.sendRealtimeInput({ audioStreamEnd: true });
    } catch {
      return;
    }

    this.lastCadenceFlushAtMs = now;
    this.resetUtteranceCadence();

    if (this.cadenceHoldMs > 0) {
      this.isCadenceHolding = true;
      if (this.cadenceHoldTimer) {
        clearTimeout(this.cadenceHoldTimer);
      }
      this.cadenceHoldTimer = setTimeout(() => {
        this.releaseCadenceHold();
      }, this.cadenceHoldMs);
    }
  }

  /**
   * Streams a 100ms 16kHz 16-bit mono PCM chunk over the active WebSocket,
   * tracking continuous speech cadence to trigger a 10-20s segment finalization flush.
   */
  sendPcmChunk(base64Pcm: string, rms?: number): void {
    if (this.isStopping) return;

    if (this.isCadenceHolding) {
      this.hasUnflushedAudio = true;
      if (this.pendingCadenceChunks.length < 40) {
        this.pendingCadenceChunks.push(base64Pcm);
      }
      return;
    }

    this.writeAudioChunk(base64Pcm);

    const now = Date.now();
    if (rms !== undefined) {
      if (this.utteranceStartAtMs === null) {
        if (rms >= 0.016) {
          this.utteranceStartAtMs = now;
          this.activeSpeechChunks = 1;
          this.breathDipChunks = 0;
          this.speechPeakEmaRms = Math.max(0.04, rms);
        }
      } else {
        const breathCutoff = Math.max(
          0.016,
          Math.min(0.14, this.speechPeakEmaRms * 0.35)
        );
        if (rms >= breathCutoff) {
          this.activeSpeechChunks++;
          this.breathDipChunks = 0;
          if (rms >= 0.02) {
            this.speechPeakEmaRms = this.speechPeakEmaRms * 0.9 + rms * 0.1;
          }
        } else {
          this.breathDipChunks++;
        }
      }
    }

    this.maybeTriggerCadenceFlush(now);
  }

  /**
   * Called by client-side VAD when an utterance pause (1400ms silence default) is detected.
   * Flushes server-side transcription immediately while keeping the Live WebSocket open
   * with zero audio token spend during the subsequent silent interval.
   */
  notifySilencePause(): void {
    this.releaseCadenceHold();
    this.lastCadenceFlushAtMs = Date.now();
    this.resetUtteranceCadence();

    if (
      this.isStopping ||
      this.isRotating ||
      !this.activeSession ||
      !this.isActiveSetupComplete
    ) {
      return;
    }
    try {
      this.activeSession.sendRealtimeInput({ audioStreamEnd: true });
    } catch {
      // Ignore transient socket error; onclose auto-recovery handles dropped sockets
    }
    if (this.isRotationPending && !this.isStopping && !this.isRotating && !this.isPaused) {
      this.isRotationPending = false;
      void this.hotSwapSession('長錄音自動無縫續連中⋯', false);
    }
  }

  /**
   * Pauses proactive rotation and auto-reconnect timers during a manual user pause
   * while flushing the trailing utterance so the server doesn't hold an open turn.
   */
  pause(): void {
    if (this.isStopping || this.isPaused) return;
    this.isPaused = true;
    this.clearRotationTimers();
    this.cancelReconnectDelay?.();
    this.cancelReconnectDelay = null;
    this.notifySilencePause();
  }

  /**
   * Resumes proactive rotation after a manual pause, cleanly reconnecting a fresh
   * WebSocket if the previous session closed or signaled goAway while paused.
   */
  async resume(): Promise<void> {
    if (this.isStopping || !this.isPaused) return;
    this.isPaused = false;

    if (!this.needsReconnectOnResume && this.activeSession && this.isActiveSetupComplete) {
      this.scheduleProactiveRotation();
      return;
    }

    this.needsReconnectOnResume = false;
    if (this.activeSession) {
      try {
        this.activeSession.close();
      } catch {
        // Ignore close error on stale paused socket
      }
      this.activeUsageTracker?.flush();
      this.activeSession = null;
      this.activeUsageTracker = null;
      this.isActiveSetupComplete = false;
    }

    const opened = await this.openConfiguredSession();
    if (this.isStopping || this.isPaused) {
      try {
        opened.session.close();
      } catch {
        // Ignore close error on cancelled resume
      }
      if (this.isPaused) {
        this.needsReconnectOnResume = true;
      }
      return;
    }

    if (opened.isClosed()) {
      this.needsReconnectOnResume = true;
      const reason = opened.getCloseReason() ? ` (${opened.getCloseReason()})` : '';
      throw new Error(`Gemini Live 連線於恢復後立即關閉${reason}，請檢查網路或 API Key。`);
    }

    this.consecutiveSendErrors = 0;
    this.activeSession = opened.session;
    this.activeUsageTracker = opened.usageTracker;
    this.isActiveSetupComplete = true;

    while (this.pendingRotationChunks.length > 0) {
      const buffered = this.pendingRotationChunks.shift();
      if (buffered) {
        this.writeAudioChunk(buffered);
      }
    }

    this.scheduleProactiveRotation();
    this.callbacks.onStatusNotice?.('');
    this.callbacks.onReconnected?.();
  }

  /**
   * Triggered when the user taps Stop:
   * 1. Flushes any buffered cadence-hold audio so trailing syllables are never dropped.
   * 2. Sends audioStreamEnd: true to finalize the server transcript immediately.
   * 3. Settles 180ms after the final inputTranscription arrives (or max finalFlushMaxWaitMs on silent tail).
   * 4. Promotes any uncommitted interim hypothesis so trailing words are preserved.
   */
  async stopAndFlush(): Promise<void> {
    const trailingStartAtMs = this.utteranceStartAtMs ?? undefined;
    this.releaseCadenceHold();
    this.resetUtteranceCadence();
    this.isStopping = true;
    this.clearRotationTimers();

    const session = this.activeSession;
    if (!session) {
      this.promoteRemainingInterim('stop-flush', trailingStartAtMs);
      this.activeUsageTracker?.flush();
      this.activeUsageTracker = null;
      return;
    }

    const needsWait = this.hasUnflushedAudio || this.latestInterimText.trim().length > 0;
    if (!needsWait) {
      try {
        session.sendRealtimeInput({ audioStreamEnd: true });
      } catch {
        // Socket may have already closed
      }
      this.close();
      return;
    }

    const drainPromise = new Promise<void>((resolve) => {
      let quietTimer: ReturnType<typeof setTimeout> | null = null;
      this.flushSignalCallback = () => {
        if (quietTimer) clearTimeout(quietTimer);
        quietTimer = setTimeout(() => {
          this.flushSignalCallback = null;
          resolve();
        }, QUIET_SETTLE_AFTER_EVENT_MS);
      };
    });

    try {
      session.sendRealtimeInput({ audioStreamEnd: true });
    } catch {
      // Socket may have already closed
    }

    await Promise.race([
      drainPromise,
      new Promise<void>((resolve) => setTimeout(resolve, this.finalFlushMaxWaitMs)),
    ]);

    this.flushSignalCallback = null;
    this.promoteRemainingInterim('stop-flush', trailingStartAtMs);
    this.close();
  }

  private emitFinalizedText(
    text: string,
    languageCode: string | undefined,
    source:
      | 'server-final'
      | 'reconnect-flush'
      | 'rotation-drain'
      | 'reconnect-exhausted'
      | 'stop-flush',
    tracker: LiveSocketUsageTracker | null,
    prevInterimChars?: number,
    utteranceStartAtMs?: number
  ): void {
    const finalized = text.trim();
    if (!finalized || NON_SPEECH_HALLUCINATION_RE.test(finalized)) return;
    if (source !== 'server-final' && finalized === this.lastFinalizedText) {
      return;
    }
    this.lastFinalizedText = finalized;
    tracker?.recordFinalTranscript(finalized);
    logInterimCommit({
      source,
      chars: finalized.length,
      prevInterimChars,
    });
    this.callbacks.onFinalSegment(finalized, languageCode, utteranceStartAtMs);
  }

  private promoteRemainingInterim(
    source: 'reconnect-flush' | 'reconnect-exhausted' | 'stop-flush',
    utteranceStartAtMs?: number
  ): void {
    const leftover = this.latestInterimText.trim();
    const startAt = utteranceStartAtMs ?? this.utteranceStartAtMs ?? undefined;
    this.latestInterimText = '';
    this.callbacks.onInterimTranscript('');
    if (leftover) {
      this.emitFinalizedText(
        leftover,
        undefined,
        source,
        this.activeUsageTracker,
        leftover.length,
        startAt
      );
    }
  }

  close(): void {
    this.isStopping = true;
    this.isPaused = false;
    this.needsReconnectOnResume = false;
    this.isActiveSetupComplete = false;
    this.hasUnflushedAudio = false;
    this.consecutiveSendErrors = 0;
    this.cancelPendingConnect?.();
    this.cancelPendingConnect = null;
    this.cancelReconnectDelay?.();
    this.cancelReconnectDelay = null;
    if (this.cadenceHoldTimer) {
      clearTimeout(this.cadenceHoldTimer);
      this.cadenceHoldTimer = null;
    }
    this.isCadenceHolding = false;
    this.pendingCadenceChunks = [];
    this.pendingRotationChunks = [];
    this.retiringInterimText = '';
    this.retiringUtteranceStartAtMs = null;
    this.retiringSessionFinalized = false;
    this.resetUtteranceCadence();
    this.clearRotationTimers();
    if (this.retiringDrainTimer) {
      clearTimeout(this.retiringDrainTimer);
      this.retiringDrainTimer = null;
    }
    if (this.retiringSession) {
      try {
        this.retiringSession.close();
      } catch {
        // Ignore already closed retiring session
      }
      this.retiringSession = null;
    }
    this.activeUsageTracker?.flush();
    this.activeUsageTracker = null;
    if (this.activeSession) {
      try {
        this.activeSession.close();
      } catch {
        // Ignore already closed
      }
      this.activeSession = null;
    }
  }
}
