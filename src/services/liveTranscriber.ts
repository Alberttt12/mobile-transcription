import {
  AudioTranscriptionConfigMode,
  GoogleGenAI,
  type LiveServerMessage,
  Modality,
  type Session,
} from '@google/genai';

export interface LiveTranscriberCallbacks {
  onSetupReady: () => void;
  onInterimTranscript: (text: string) => void;
  onFinalSegment: (text: string, languageCode?: string) => void;
  onStatusNotice?: (notice: string) => void;
  onError: (err: Error) => void;
}

export interface LiveTranscriberOptions {
  apiKey: string;
  customVocabulary?: string[];
  callbacks: LiveTranscriberCallbacks;
  /** Injectable client factory for unit testing */
  clientFactory?: (apiKey: string) => GoogleGenAI;
  /** Override 9m15s proactive socket rotation interval for testing */
  rotateIntervalMs?: number;
}

const LIVE_TRANSCRIBE_MODEL = 'gemini-3.5-transcribe-live';
// Gemini 3.5 Transcribe Live sessions last up to 10 minutes; proactively hot-swap at 9m15s with zero audio drop
const DEFAULT_ROTATE_INTERVAL_MS = 9.25 * 60 * 1000;
const FINAL_FLUSH_MAX_WAIT_MS = 700;
const QUIET_SETTLE_AFTER_EVENT_MS = 180;

export class GeminiLiveTranscriber {
  private readonly ai: GoogleGenAI;
  private readonly customVocabulary: string[];
  private readonly callbacks: LiveTranscriberCallbacks;
  private readonly rotateIntervalMs: number;

  private activeSession: Session | null = null;
  private isActiveSetupComplete = false;
  private isStopping = false;
  private isRotating = false;
  private resumeHandle: string | undefined;
  private latestInterimText = '';
  private rotationTimer: ReturnType<typeof setTimeout> | null = null;
  private pendingRotationChunks: string[] = [];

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
    this.customVocabulary = (options.customVocabulary ?? [])
      .map((term) => term.trim())
      .filter(Boolean)
      .slice(0, 100);
    this.callbacks = options.callbacks;
    this.rotateIntervalMs = options.rotateIntervalMs ?? DEFAULT_ROTATE_INTERVAL_MS;
  }

  /**
   * Opens the Gemini Live WebSocket and resolves strictly AFTER setupComplete arrives,
   * preventing premature audio chunks from cancelling short sessions.
   */
  async connect(): Promise<void> {
    this.isStopping = false;
    const { session } = await this.openConfiguredSession(true);
    this.activeSession = session;
    this.isActiveSetupComplete = true;
    this.scheduleProactiveRotation();
    this.callbacks.onSetupReady();
  }

  private openConfiguredSession(isPrimaryBoot: boolean): Promise<{ session: Session }> {
    return new Promise<{ session: Session }>((resolve, reject) => {
      let settled = false;
      let openedSession: Session | null = null;

      const setupTimeout = setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error('Gemini Live WebSocket 握手逾時，請檢查網路或 API Key。'));
        }
      }, 8000);

      this.ai.live
        .connect({
          model: LIVE_TRANSCRIBE_MODEL,
          config: {
            responseModalities: [Modality.TEXT],
            inputAudioTranscription: {
              mode: AudioTranscriptionConfigMode.VERBATIM,
              ...(this.customVocabulary.length > 0
                ? { customVocabulary: this.customVocabulary }
                : {}),
            },
            sessionResumption: this.resumeHandle
              ? { handle: this.resumeHandle }
              : {},
            contextWindowCompression: {
              slidingWindow: {},
            },
          },
          callbacks: {
            onopen: () => {
              // Wait for server setupComplete message before sending audio chunks
            },
            onmessage: (msg: LiveServerMessage) => {
              if (msg.setupComplete && !settled) {
                settled = true;
                clearTimeout(setupTimeout);
                if (openedSession) {
                  resolve({ session: openedSession });
                } else {
                  // Handle synchronous callback edge case where connect promise resolves on microtask
                  queueMicrotask(() => {
                    if (openedSession) resolve({ session: openedSession });
                  });
                }
              }
              this.handleServerMessage(msg);
            },
            onerror: (errEv: ErrorEvent) => {
              const message =
                errEv?.message || 'Gemini Live 串流連線發生錯誤，請確認 API Key 是否有效。';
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
            onclose: () => {
              if (!settled) {
                settled = true;
                clearTimeout(setupTimeout);
                reject(new Error('Gemini Live 連線於初始化完成前關閉，請檢查 API Key 權限。'));
                return;
              }
              // Unexpected mid-recording drop on long calls: seamlessly recover
              if (!this.isStopping && !this.isRotating && this.activeSession === openedSession) {
                void this.hotSwapSession('偵測到連線重置，正在無縫續連⋯');
              }
            },
          },
        })
        .then((session) => {
          openedSession = session;
        })
        .catch((err: unknown) => {
          if (!settled) {
            settled = true;
            clearTimeout(setupTimeout);
            reject(err instanceof Error ? err : new Error(String(err)));
          }
        });
    });
  }

  private handleServerMessage(msg: LiveServerMessage): void {
    if (msg.sessionResumptionUpdate?.resumable && msg.sessionResumptionUpdate.newHandle) {
      this.resumeHandle = msg.sessionResumptionUpdate.newHandle;
    }

    if (msg.goAway && !this.isStopping && !this.isRotating) {
      void this.hotSwapSession('長會議滿 10 分鐘自動無縫切換通道⋯');
    }

    const content = msg.serverContent;
    if (!content) return;

    if (content.interimInputTranscription?.text !== undefined) {
      const interim = content.interimInputTranscription.text.trim();
      if (interim) {
        this.latestInterimText = interim;
        this.callbacks.onInterimTranscript(interim);
      }
    }

    if (content.inputTranscription?.text !== undefined) {
      const finalized = content.inputTranscription.text.trim();
      this.latestInterimText = '';
      this.callbacks.onInterimTranscript('');
      if (finalized) {
        this.callbacks.onFinalSegment(
          finalized,
          content.inputTranscription.languageCode
        );
      }
      this.flushSignalCallback?.();
    } else if (content.turnComplete || content.generationComplete) {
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

    const retiringSession = this.activeSession;
    try {
      const { session: nextSession } = await this.openConfiguredSession(false);
      this.activeSession = nextSession;
      this.isActiveSetupComplete = true;

      // Flush any chunks captured while previous socket had already closed
      while (this.pendingRotationChunks.length > 0) {
        const buffered = this.pendingRotationChunks.shift();
        if (buffered) {
          this.sendPcmChunk(buffered);
        }
      }

      if (retiringSession) {
        try {
          retiringSession.sendRealtimeInput({ audioStreamEnd: true });
          setTimeout(() => {
            try {
              retiringSession.close();
            } catch {
              // Ignore close error on retiring socket
            }
          }, 600);
        } catch {
          // Ignore if retiring socket already closed
        }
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

  /**
   * Streams a 100ms 16kHz 16-bit mono PCM chunk over the active WebSocket.
   */
  sendPcmChunk(base64Pcm: string): void {
    if (this.isStopping) return;

    if (!this.activeSession || !this.isActiveSetupComplete) {
      if (this.pendingRotationChunks.length < 50) {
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
    } catch {
      if (this.pendingRotationChunks.length < 50) {
        this.pendingRotationChunks.push(base64Pcm);
      }
    }
  }

  /**
   * Triggered when the user taps Stop:
   * 1. Sends audioStreamEnd: true to bypass the 800ms VAD silence wait.
   * 2. Waits up to 700ms max (or 180ms settle after final inputTranscription) so silent endings never hang.
   * 3. Promotes any uncommitted interim hypothesis so trailing words are preserved.
   */
  async stopAndFlush(): Promise<void> {
    this.isStopping = true;
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
      this.rotationTimer = null;
    }

    const session = this.activeSession;
    if (!session) {
      this.promoteRemainingInterim();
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
      new Promise<void>((resolve) => setTimeout(resolve, FINAL_FLUSH_MAX_WAIT_MS)),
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
      this.callbacks.onFinalSegment(leftover);
    }
  }

  close(): void {
    this.isStopping = true;
    this.isActiveSetupComplete = false;
    if (this.rotationTimer) {
      clearTimeout(this.rotationTimer);
      this.rotationTimer = null;
    }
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
