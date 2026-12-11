import { encodePcmChunksToWavBase64 } from './audioCapture';

export interface VadStats {
  totalChunks: number;
  forwardedChunks: number;
  skippedChunks: number;
  savedPercent: number;
  isSpeaking: boolean;
}

class AdaptiveThresholdTracker {
  private readonly minOnsetRms: number;
  private noiseFloorRms = 0.012;

  constructor(minOnsetRms = 0.03) {
    this.minOnsetRms = minOnsetRms;
  }

  get onsetThreshold(): number {
    return Math.max(this.minOnsetRms, Math.min(0.085, this.noiseFloorRms * 2.35));
  }

  get sustainThreshold(): number {
    return Math.max(0.021, this.onsetThreshold * 0.72);
  }

  updateAmbientFloor(rms: number): void {
    if (rms < this.onsetThreshold) {
      const updated = this.noiseFloorRms * 0.96 + rms * 0.04;
      this.noiseFloorRms = Math.max(0.005, Math.min(0.032, updated));
    }
  }

  reset(): void {
    this.noiseFloorRms = 0.012;
  }
}

export interface LiveVadStreamGateOptions {
  /** Number of 100ms chunks buffered prior to speech onset (default: 4 = 400ms) */
  preRollChunks?: number;
  /** Number of consecutive 100ms silent chunks before pausing stream (default: 5 = 500ms) */
  hangoverChunks?: number;
  /** Minimum RMS threshold to trigger speech onset (default: 0.03) */
  minOnsetRms?: number;
  onForwardChunk: (base64Pcm: string, rms: number) => void;
  onSilencePause: () => void;
  onGateStateChange?: (isSpeaking: boolean, savedPercent: number) => void;
}

/**
 * Client-side adaptive VAD gate for Gemini 3.5 Transcribe Live mode.
 * Preserves 100% character-by-character live streaming during speech (with 400ms pre-roll
 * so opening consonants are never clipped) while dropping silent intervals and proactively
 * flushing server VAD on 500ms pauses.
 */
export class LiveVadStreamGate {
  private readonly preRollMax: number;
  private readonly hangoverMax: number;
  private readonly tracker: AdaptiveThresholdTracker;
  private readonly onForwardChunk: (base64Pcm: string, rms: number) => void;
  private readonly onSilencePause: () => void;
  private readonly onGateStateChange?: (isSpeaking: boolean, savedPercent: number) => void;

  private preRollBuffer: Array<{ base64Pcm: string; rms: number }> = [];
  private isSpeaking = false;
  private trailingSilenceChunks = 0;
  private totalChunks = 0;
  private forwardedChunks = 0;

  constructor(options: LiveVadStreamGateOptions) {
    this.preRollMax = options.preRollChunks ?? 4;
    this.hangoverMax = options.hangoverChunks ?? 5;
    this.tracker = new AdaptiveThresholdTracker(options.minOnsetRms ?? 0.03);
    this.onForwardChunk = options.onForwardChunk;
    this.onSilencePause = options.onSilencePause;
    this.onGateStateChange = options.onGateStateChange;
  }

  processChunk(chunk: { base64Pcm: string; rms: number }): void {
    this.totalChunks++;

    if (this.isSpeaking) {
      this.forwardedChunks++;
      this.onForwardChunk(chunk.base64Pcm, chunk.rms);

      if (chunk.rms >= this.tracker.sustainThreshold) {
        this.trailingSilenceChunks = 0;
      } else {
        this.trailingSilenceChunks++;
        if (this.trailingSilenceChunks >= this.hangoverMax) {
          this.isSpeaking = false;
          this.trailingSilenceChunks = 0;
          this.preRollBuffer = [];
          this.onSilencePause();
          this.onGateStateChange?.(false, this.getSavedPercent());
        }
      }
      return;
    }

    if (chunk.rms >= this.tracker.onsetThreshold) {
      this.isSpeaking = true;
      this.trailingSilenceChunks = 0;

      while (this.preRollBuffer.length > 0) {
        const pre = this.preRollBuffer.shift();
        if (pre !== undefined) {
          this.forwardedChunks++;
          this.onForwardChunk(pre.base64Pcm, pre.rms);
        }
      }

      this.forwardedChunks++;
      this.onForwardChunk(chunk.base64Pcm, chunk.rms);
      this.onGateStateChange?.(true, this.getSavedPercent());
    } else {
      this.tracker.updateAmbientFloor(chunk.rms);
      if (this.preRollMax > 0) {
        if (this.preRollBuffer.length >= this.preRollMax) {
          this.preRollBuffer.shift();
        }
        this.preRollBuffer.push({ base64Pcm: chunk.base64Pcm, rms: chunk.rms });
      }
      if (this.totalChunks % 8 === 0) {
        this.onGateStateChange?.(false, this.getSavedPercent());
      }
    }
  }

  getSavedPercent(): number {
    if (this.totalChunks === 0) return 0;
    const skipped = Math.max(0, this.totalChunks - this.forwardedChunks);
    return Math.round((skipped / this.totalChunks) * 100);
  }

  getStats(): VadStats {
    const skippedChunks = Math.max(0, this.totalChunks - this.forwardedChunks);
    return {
      totalChunks: this.totalChunks,
      forwardedChunks: this.forwardedChunks,
      skippedChunks,
      savedPercent: this.getSavedPercent(),
      isSpeaking: this.isSpeaking,
    };
  }

  reset(): void {
    this.preRollBuffer = [];
    this.isSpeaking = false;
    this.trailingSilenceChunks = 0;
    this.totalChunks = 0;
    this.forwardedChunks = 0;
    this.tracker.reset();
  }
}

export interface EcoUtteranceAudio {
  wavBase64: string;
  startOffsetMs: number;
  durationMs: number;
}

export interface EcoVadSegmenterOptions {
  /** Pre-roll chunks kept before speech onset (default: 4 = 400ms) */
  preRollChunks?: number;
  /** Consecutive silent chunks to cut a finished sentence (default: 6 = 600ms) */
  pauseCutChunks?: number;
  /** Soft max chunks to cut at a 200ms micro-breath (default: 65 = 6.5s) */
  softMaxChunks?: number;
  /** Hard max chunks for non-stop speech without breath pauses (default: 95 = 9.5s) */
  hardMaxChunks?: number;
  /** Minimum active voice chunks required to emit an utterance (default: 2 = 200ms, filters isolated clicks) */
  minSpeechActiveChunks?: number;
  /** Minimum RMS threshold to trigger speech onset (default: 0.03) */
  minOnsetRms?: number;
  onUtteranceWav: (utterance: EcoUtteranceAudio) => void;
  onActivityChange?: (isSpeaking: boolean, savedPercent: number) => void;
}

/**
 * Local VAD sentence segmenter for Quota-Saver ("超省額度") mode.
 * Slices spoken audio into clean 16kHz mono WAV utterances at natural pauses (600ms) or 6.5-9.5s breath boundaries
 * while discarding 100% of silent gaps so Gemini 3.5 Flash-Lite can transcribe + translate reliably in a single call.
 */
export class EcoVadSegmenter {
  private readonly preRollMax: number;
  private readonly pauseCutMax: number;
  private readonly softMaxChunks: number;
  private readonly hardMaxChunks: number;
  private readonly minSpeechActiveChunks: number;
  private readonly tracker: AdaptiveThresholdTracker;
  private readonly onUtteranceWav: (utterance: EcoUtteranceAudio) => void;
  private readonly onActivityChange?: (isSpeaking: boolean, savedPercent: number) => void;

  private preRollPcm: Int16Array[] = [];
  private utteranceChunks: Int16Array[] = [];
  private utteranceStartOffsetMs = 0;
  private isSpeaking = false;
  private speechActiveChunks = 0;
  private trailingSilenceChunks = 0;
  private totalChunks = 0;
  private emittedChunks = 0;

  constructor(options: EcoVadSegmenterOptions) {
    this.preRollMax = options.preRollChunks ?? 4;
    this.pauseCutMax = options.pauseCutChunks ?? 6;
    this.softMaxChunks = options.softMaxChunks ?? 65;
    this.hardMaxChunks = options.hardMaxChunks ?? 95;
    this.minSpeechActiveChunks = options.minSpeechActiveChunks ?? 2;
    this.tracker = new AdaptiveThresholdTracker(options.minOnsetRms ?? 0.03);
    this.onUtteranceWav = options.onUtteranceWav;
    this.onActivityChange = options.onActivityChange;
  }

  processChunk(chunk: { pcm16: Int16Array; rms: number }, elapsedOffsetMs: number): void {
    this.totalChunks++;

    if (!this.isSpeaking) {
      if (chunk.rms >= this.tracker.onsetThreshold) {
        this.isSpeaking = true;
        const preCount = this.preRollPcm.length;
        this.utteranceStartOffsetMs = Math.max(0, elapsedOffsetMs - (preCount + 1) * 100);
        this.utteranceChunks = [...this.preRollPcm, chunk.pcm16];
        this.preRollPcm = [];
        this.speechActiveChunks = 1;
        this.trailingSilenceChunks = 0;
        this.onActivityChange?.(true, this.getSavedPercent());
      } else {
        this.tracker.updateAmbientFloor(chunk.rms);
        if (this.preRollMax > 0) {
          if (this.preRollPcm.length >= this.preRollMax) {
            this.preRollPcm.shift();
          }
          this.preRollPcm.push(chunk.pcm16);
        }
        if (this.totalChunks % 8 === 0) {
          this.onActivityChange?.(false, this.getSavedPercent());
        }
      }
      return;
    }

    this.utteranceChunks.push(chunk.pcm16);
    if (chunk.rms >= this.tracker.sustainThreshold) {
      this.speechActiveChunks++;
      this.trailingSilenceChunks = 0;
    } else {
      this.trailingSilenceChunks++;
    }

    // 1. Natural sentence pause (600ms silence)
    if (this.trailingSilenceChunks >= this.pauseCutMax) {
      const excessSilence = Math.max(0, this.trailingSilenceChunks - 2);
      const trimmed =
        excessSilence > 0
          ? this.utteranceChunks.slice(0, this.utteranceChunks.length - excessSilence)
          : this.utteranceChunks;

      if (this.speechActiveChunks >= this.minSpeechActiveChunks && trimmed.length > 0) {
        this.emitSegment(trimmed, this.utteranceStartOffsetMs);
      }

      this.isSpeaking = false;
      this.utteranceChunks = [];
      this.speechActiveChunks = 0;
      this.trailingSilenceChunks = 0;
      this.onActivityChange?.(false, this.getSavedPercent());
      return;
    }

    // 2. Soft breath cut on long continuous speech (>= 6.5s with >= 200ms micro-pause)
    if (
      this.utteranceChunks.length >= this.softMaxChunks &&
      this.trailingSilenceChunks >= 2
    ) {
      if (this.speechActiveChunks >= this.minSpeechActiveChunks) {
        this.emitSegment(this.utteranceChunks, this.utteranceStartOffsetMs);
      }
      this.isSpeaking = false;
      this.utteranceChunks = [];
      this.speechActiveChunks = 0;
      this.trailingSilenceChunks = 0;
      this.onActivityChange?.(false, this.getSavedPercent());
      return;
    }

    // 3. Hard ceiling for rapid non-stop speech (>= 9.5s with zero pause): keep 200ms overlap
    if (this.utteranceChunks.length >= this.hardMaxChunks) {
      const overlap = this.utteranceChunks.slice(-2);
      this.emitSegment(this.utteranceChunks, this.utteranceStartOffsetMs);
      this.utteranceStartOffsetMs = Math.max(0, elapsedOffsetMs - overlap.length * 100);
      this.utteranceChunks = [...overlap];
      this.speechActiveChunks = 1;
      this.trailingSilenceChunks = 0;
    }
  }

  /**
   * Flushes any trailing spoken audio immediately when the user presses Stop.
   */
  flushRemaining(): void {
    if (this.isSpeaking && this.utteranceChunks.length > 0) {
      const excessSilence = Math.max(0, this.trailingSilenceChunks - 2);
      const trimmed =
        excessSilence > 0
          ? this.utteranceChunks.slice(0, this.utteranceChunks.length - excessSilence)
          : this.utteranceChunks;

      if (this.speechActiveChunks >= 1 && trimmed.length > 0) {
        this.emitSegment(trimmed, this.utteranceStartOffsetMs);
      }
    }

    this.isSpeaking = false;
    this.utteranceChunks = [];
    this.preRollPcm = [];
    this.speechActiveChunks = 0;
    this.trailingSilenceChunks = 0;
    this.onActivityChange?.(false, this.getSavedPercent());
  }

  private emitSegment(chunks: Int16Array[], startOffsetMs: number): void {
    this.emittedChunks += chunks.length;
    const wavBase64 = encodePcmChunksToWavBase64(chunks, 16000);
    this.onUtteranceWav({
      wavBase64,
      startOffsetMs,
      durationMs: chunks.length * 100,
    });
  }

  getSavedPercent(): number {
    if (this.totalChunks === 0) return 0;
    const activePlusBuffered =
      this.emittedChunks + (this.isSpeaking ? this.utteranceChunks.length : 0);
    const skipped = Math.max(0, this.totalChunks - activePlusBuffered);
    return Math.round((skipped / this.totalChunks) * 100);
  }

  getStats(): VadStats {
    const forwardedChunks =
      this.emittedChunks + (this.isSpeaking ? this.utteranceChunks.length : 0);
    const skippedChunks = Math.max(0, this.totalChunks - forwardedChunks);
    return {
      totalChunks: this.totalChunks,
      forwardedChunks,
      skippedChunks,
      savedPercent: this.getSavedPercent(),
      isSpeaking: this.isSpeaking,
    };
  }

  reset(): void {
    this.preRollPcm = [];
    this.utteranceChunks = [];
    this.utteranceStartOffsetMs = 0;
    this.isSpeaking = false;
    this.speechActiveChunks = 0;
    this.trailingSilenceChunks = 0;
    this.totalChunks = 0;
    this.emittedChunks = 0;
    this.tracker.reset();
  }
}
