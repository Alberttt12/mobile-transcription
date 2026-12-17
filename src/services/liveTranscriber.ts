import {
  AudioTranscriptionConfigMode,
  EndSensitivity,
  GoogleGenAI,
  type LiveServerMessage,
  Modality,
  type Session,
} from '@google/genai';
import type { ApiTokenUsageDelta } from '../types/usage';
import { extractGenerateContentUsage } from './usageMonitor';

export interface LiveTranscriberCallbacks {
  onSetupReady: () => void;
  onInterimTranscript: (text: string) => void;
  onFinalSegment: (text: string, languageCode?: string) => void;
  onStatusNotice?: (notice: string) => void;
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
  /** Override final flush max wait timeout (ms) for testing */
  finalFlushMaxWaitMs?: number;
  /** Soft punctuation cadence flush threshold (ms, default: 5000) */
  softPunctuationFlushMs?: number;
  /** Soft micro-breath cadence flush threshold (ms, default: 5500) */
  softBreathFlushMs?: number;
  /** Hard continuous speech cadence flush threshold (ms, default: 8500) */
  hardUtteranceFlushMs?: number;
  /** Brief audio hold window after cadence audioStreamEnd (ms, default: 150) */
  cadenceHoldMs?: number;
  /** Cooldown between consecutive cadence flushes (ms, default: 2000) */
  cadenceCooldownMs?: number;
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

export const LIVE_TRANSCRIBE_MODEL = 'gemini-transcribe-live-1' as const;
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

const DEFAULT_SOFT_PUNCTUATION_FLUSH_MS = 5000;
const DEFAULT_SOFT_BREATH_FLUSH_MS = 5500;
const DEFAULT_HARD_UTTERANCE_FLUSH_MS = 8500;
const DEFAULT_CADENCE_HOLD_MS = 150;
const DEFAULT_CADENCE_COOLDOWN_MS = 2000;
const SENTENCE_END_REGEX = /[.!?。？！]["'”’」』]?\s*$/;

export class GeminiLiveTranscriber {
  private readonly ai: GoogleGenAI;
  private readonly languageCodes: string[];
  private readonly customVocabulary: string[];
  private readonly callbacks: LiveTranscriberCallbacks;
  private readonly rotateIntervalMs: number;
  private readonly finalFlushMaxWaitMs: number;
  private readonly softPunctuationFlushMs: number;
  private readonly softBreathFlushMs: number;
  private readonly hardUtteranceFlushMs: number;
  private readonly cadenceHoldMs: number;
  private readonly cadenceCooldownMs: number;

  private activeSession: Session | null = null;
  private activeUsageTracker: LiveSocketUsageTracker | null = null;
  private isActiveSetupComplete = false;
  private isStopping = false;
  private isRotating = false;
  private latestInterimText = '';
  private rotationTimer: ReturnType<typeof setTimeout> | null = null;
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

  constructor(options: LiveTranscriberOptions) {
    const factory =
      options.clientFactory ??
      ((key: string) =>
        new GoogleGenAI({
          apiKey: key,
          httpOptions: { apiVersion: 'v1beta' },
        }));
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
  }

  /**
   * Opens the Gemini Live WebSocket and resolves strictly AFTER both `session` is returned
   * AND `setupComplete` has been received (compatible whether the SDK fires `onmessage(setupComplete)`
   * synchronously before resolving `connect()` or asynchronously after).
   */
  async connect(): Promise<void> {
    this.isStopping = false;
    const { session, usageTracker } = await this.openConfiguredSession(true);
    this.activeSession = session;
    this.activeUsageTracker = usageTracker;
    this.isActiveSetupComplete = true;
    this.scheduleProactiveRotation();
    this.callbacks.onSetupReady();
  }

  private openConfiguredSession(
    isPrimaryBoot: boolean
  ): Promise<{ session: Session; usageTracker: LiveSocketUsageTracker }> {
    return new Promise<{ session: Session; usageTracker: LiveSocketUsageTracker }>(
      (resolve, reject) => {
        let settled = false;
        let gotSetupComplete = false;
        let openedSession: Session | null = null;
        const socketTracker = new LiveSocketUsageTracker(this.callbacks.onUsage);

        const setupTimeout = setTimeout(() => {
          if (!settled) {
            settled = true;
            reject(new Error('Gemini Live WebSocket 握手逾時，請檢查網路或 API Key。'));
          }
        }, 8000);

        const tryResolveIfReady = () => {
          if (settled || !openedSession) return;
          const sessionHasSetup = Boolean(
            (openedSession as unknown as { setupComplete?: unknown }).setupComplete
          );
          if (gotSetupComplete || sessionHasSetup) {
            settled = true;
            clearTimeout(setupTimeout);
            socketTracker.recordSessionOpened();
            resolve({ session: openedSession, usageTracker: socketTracker });
          }
        };

        this.ai.live
          .connect({
            model: LIVE_TRANSCRIBE_MODEL,
            config: {
              responseModalities: [Modality.TEXT],
              realtimeInputConfig: {
                automaticActivityDetection: {
                  endOfSpeechSensitivity: EndSensitivity.END_SENSITIVITY_HIGH,
                  silenceDurationMs: 450,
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
                const rawMsg = msg as unknown as Record<string, unknown>;
                if (msg.setupComplete || rawMsg['setup_complete']) {
                  gotSetupComplete = true;
                  tryResolveIfReady();
                }
                this.handleServerMessage(msg, socketTracker);
              },
              onerror: (errEv: ErrorEvent) => {
                const message =
                  errEv?.message ||
                  'Gemini Live 串流連線發生錯誤，請確認 API Key 是否有效。';
                if (!settled) {
                  settled = true;
                  clearTimeout(setupTimeout);
                  reject(new Error(message));
                  return;
                }
                if (!this.isStopping && isPrimaryBoot) {
                  this.callbacks.onError(new Error(message));
                }
              },
              onclose: (closeEv?: CloseEvent) => {
                if (!settled) {
                  settled = true;
                  clearTimeout(setupTimeout);
                  const reason = closeEv?.reason ? ` (${closeEv.reason})` : '';
                  reject(
                    new Error(`Gemini Live 連線於初始化完成前關閉${reason}，請檢查 API Key 權限。`)
                  );
                  return;
                }
                // Unexpected mid-recording drop on long calls: seamlessly recover
                if (
                  !this.isStopping &&
                  !this.isRotating &&
                  this.activeSession === openedSession
                ) {
                  this.isActiveSetupComplete = false;
                  this.activeSession = null;
                  void this.hotSwapSession('偵測到連線重置，正在無縫續連⋯');
                }
              },
            },
          })
          .then((session) => {
            openedSession = session;
            tryResolveIfReady();
          })
          .catch((err: unknown) => {
            if (!settled) {
              settled = true;
              clearTimeout(setupTimeout);
              reject(err instanceof Error ? err : new Error(String(err)));
            }
          });
      }
    );
  }

  private handleServerMessage(
    msg: LiveServerMessage,
    socketTracker: LiveSocketUsageTracker
  ): void {
    const rawMsg = msg as unknown as Record<string, unknown>;
    const rawUsage = msg.usageMetadata ?? rawMsg['usage_metadata'];
    if (rawUsage) {
      socketTracker.recordServerUsage(rawUsage);
    }

    if ((msg.goAway || rawMsg['go_away']) && !this.isStopping && !this.isRotating) {
      void this.hotSwapSession('長會議滿 10 分鐘自動無縫切換通道⋯');
    }

    const content = (msg.serverContent ??
      rawMsg['server_content']) as RawServerContentWire | undefined;
    if (!content) return;

    const interimObj =
      content.interimInputTranscription ?? content.interim_input_transcription;
    if (interimObj?.text !== undefined) {
      const interim = interimObj.text.trim();
      if (interim) {
        this.latestInterimText = interim;
        const now = Date.now();
        if (this.utteranceStartAtMs === null) {
          this.utteranceStartAtMs = now;
        }
        this.callbacks.onInterimTranscript(interim);
        this.maybeTriggerCadenceFlush(now);
      }
    }

    const finalObj = content.inputTranscription ?? content.input_transcription;
    if (finalObj?.text !== undefined) {
      const finalized = finalObj.text.trim();
      this.latestInterimText = '';
      this.resetUtteranceCadence();
      this.releaseCadenceHold();
      this.callbacks.onInterimTranscript('');
      if (finalized) {
        socketTracker.recordFinalTranscript(finalized);
        this.callbacks.onFinalSegment(
          finalized,
          finalObj.languageCode ?? finalObj.language_code
        );
      }
      this.flushSignalCallback?.();
    } else if (
      content.turnComplete ||
      content.turn_complete ||
      content.generationComplete ||
      content.generation_complete
    ) {
      this.flushSignalCallback?.();
    }
  }

  private scheduleProactiveRotation(): void {
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
    }
    this.rotationTimer = setTimeout(() => {
      if (!this.isStopping) {
        void this.hotSwapSession('長錄音自動無縫續連中⋯');
      }
    }, this.rotateIntervalMs);
  }

  /**
   * Pre-connects a fresh Live WebSocket in the background before the 10-minute session cap,
   * swaps the audio stream atomically, and drains the retiring socket so zero words are lost.
   */
  private async hotSwapSession(notice: string): Promise<void> {
    if (this.isRotating || this.isStopping) return;
    this.isRotating = true;
    this.callbacks.onStatusNotice?.(notice);

    if (this.cadenceHoldTimer) {
      clearTimeout(this.cadenceHoldTimer);
      this.cadenceHoldTimer = null;
    }
    this.isCadenceHolding = false;
    while (this.pendingCadenceChunks.length > 0) {
      const held = this.pendingCadenceChunks.shift();
      if (held && this.pendingRotationChunks.length < 60) {
        this.pendingRotationChunks.push(held);
      }
    }
    this.resetUtteranceCadence();

    const retiringSession = this.activeSession;
    const retiringTracker = this.activeUsageTracker;
    try {
      const retryDelaysMs = [500, 1500];
      let nextConn: { session: Session; usageTracker: LiveSocketUsageTracker } | null =
        null;
      let lastErr: unknown;
      for (let attempt = 0; attempt <= retryDelaysMs.length; attempt++) {
        if (this.isStopping) return;
        try {
          nextConn = await this.openConfiguredSession(false);
          break;
        } catch (err) {
          lastErr = err;
          if (attempt < retryDelaysMs.length && !this.isStopping) {
            await new Promise((r) => setTimeout(r, retryDelaysMs[attempt]));
          }
        }
      }
      if (!nextConn) {
        throw lastErr instanceof Error ? lastErr : new Error('長錄音自動續連失敗');
      }
      if (this.isStopping) {
        try {
          nextConn.session.close();
        } catch {
          // Ignore close error if stopping
        }
        return;
      }

      const { session: nextSession, usageTracker: nextTracker } = nextConn;
      this.activeSession = nextSession;
      this.activeUsageTracker = nextTracker;
      this.isActiveSetupComplete = true;

      while (this.pendingRotationChunks.length > 0) {
        const buffered = this.pendingRotationChunks.shift();
        if (buffered) {
          this.writeAudioChunk(buffered);
        }
      }

      if (retiringSession) {
        try {
          retiringSession.sendRealtimeInput({ audioStreamEnd: true });
          setTimeout(() => {
            retiringTracker?.flush();
            try {
              retiringSession.close();
            } catch {
              // Ignore close error on retiring socket
            }
          }, 800);
        } catch {
          retiringTracker?.flush();
        }
      } else {
        retiringTracker?.flush();
      }

      this.scheduleProactiveRotation();
      this.callbacks.onStatusNotice?.('');
    } catch (err) {
      if (!this.isStopping) {
        this.callbacks.onError(
          err instanceof Error ? err : new Error('長錄音自動續連失敗')
        );
      }
    } finally {
      this.isRotating = false;
    }
  }

  private writeAudioChunk(base64Pcm: string): void {
    if (!this.activeSession || !this.isActiveSetupComplete) {
      if (this.pendingRotationChunks.length < 60) {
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
      this.activeUsageTracker?.recordPcmChunk(base64Pcm);
    } catch {
      if (this.pendingRotationChunks.length < 60) {
        this.pendingRotationChunks.push(base64Pcm);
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
      this.latestInterimText.length >= 20 &&
      SENTENCE_END_REGEX.test(this.latestInterimText);
    const hitMicroBreath =
      elapsed >= this.softBreathFlushMs && this.breathDipChunks >= 2;
    const hitHardCap = elapsed >= this.hardUtteranceFlushMs;

    if (hitSentenceBoundary || hitMicroBreath || hitHardCap) {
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
   * tracking continuous speech cadence to trigger a 5-8.5s segment finalization flush.
   */
  sendPcmChunk(base64Pcm: string, rms?: number): void {
    if (this.isStopping) return;

    if (this.isCadenceHolding) {
      if (this.pendingCadenceChunks.length < 40) {
        this.pendingCadenceChunks.push(base64Pcm);
      }
      return;
    }

    this.writeAudioChunk(base64Pcm);

    const now = Date.now();
    if (rms !== undefined) {
      if (this.utteranceStartAtMs === null) {
        if (rms >= 0.03) {
          this.utteranceStartAtMs = now;
          this.activeSpeechChunks = 1;
          this.breathDipChunks = 0;
          this.speechPeakEmaRms = Math.max(0.08, rms);
        }
      } else {
        const breathCutoff = Math.max(
          0.032,
          Math.min(0.14, this.speechPeakEmaRms * 0.35)
        );
        if (rms >= breathCutoff) {
          this.activeSpeechChunks++;
          this.breathDipChunks = 0;
          if (rms >= 0.04) {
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
   * Called by client-side VAD when an utterance pause (700ms silence) is detected.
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
  }

  /**
   * Triggered when the user taps Stop:
   * 1. Flushes any buffered cadence-hold audio so trailing syllables are never dropped.
   * 2. Sends audioStreamEnd: true to finalize the server transcript immediately.
   * 3. Settles 180ms after the final inputTranscription arrives (or max finalFlushMaxWaitMs on silent tail).
   * 4. Promotes any uncommitted interim hypothesis so trailing words are preserved.
   */
  async stopAndFlush(): Promise<void> {
    this.releaseCadenceHold();
    this.resetUtteranceCadence();
    this.isStopping = true;
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
      this.rotationTimer = null;
    }

    const session = this.activeSession;
    if (!session) {
      this.promoteRemainingInterim();
      this.activeUsageTracker?.flush();
      this.activeUsageTracker = null;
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
    this.promoteRemainingInterim();
    this.close();
  }

  private promoteRemainingInterim(): void {
    const leftover = this.latestInterimText.trim();
    this.latestInterimText = '';
    this.callbacks.onInterimTranscript('');
    if (leftover) {
      this.activeUsageTracker?.recordFinalTranscript(leftover);
      this.callbacks.onFinalSegment(leftover);
    }
  }

  close(): void {
    this.isStopping = true;
    this.isActiveSetupComplete = false;
    if (this.cadenceHoldTimer) {
      clearTimeout(this.cadenceHoldTimer);
      this.cadenceHoldTimer = null;
    }
    this.isCadenceHolding = false;
    this.pendingCadenceChunks = [];
    this.resetUtteranceCadence();
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
      this.rotationTimer = null;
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
