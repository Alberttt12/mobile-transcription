import type { AudioCaptureProfile } from '../types/recording';
import { encodePcmChunksToWavBase64 } from './audioCapture';
import { logVadChunk } from './debugLogger';

export interface VadStats {
  totalChunks: number;
  forwardedChunks: number;
  skippedChunks: number;
  savedPercent: number;
  isSpeaking: boolean;
}

class AdaptiveThresholdTracker {
  private readonly minOnsetRms: number;
  private readonly maxNoiseFloorRms: number;
  private readonly maxOnsetThreshold: number;
  private readonly onsetMultiplier: number;
  private readonly sustainRatio: number;
  private readonly allowSpeakingFloorAdapt: boolean;
  private readonly adaptWindowFrames: number;
  private readonly adaptMaxFloorCandidate: number;
  private readonly adaptMaxVarianceRatio: number;
  private readonly adaptMaxVarianceDelta: number;
  private readonly adaptBlendWeight: number;

  private noiseFloorRms = 0.006;
  private speakingWindowFrames = 0;
  private speakingWindowMinRms = Infinity;
  private speakingWindowMaxRms = 0;

  constructor(
    minOnsetRms = 0.016,
    captureProfile: AudioCaptureProfile = 'standard'
  ) {
    this.minOnsetRms = minOnsetRms;
    if (captureProfile === 'broadcast') {
      this.maxNoiseFloorRms = 0.028;
      this.maxOnsetThreshold = 0.062;
      this.onsetMultiplier = 1.6;
      this.sustainRatio = 0.56;
      this.allowSpeakingFloorAdapt = false;
      this.adaptWindowFrames = 40;
      this.adaptMaxFloorCandidate = 0.045;
      this.adaptMaxVarianceRatio = 1.22;
      this.adaptMaxVarianceDelta = 0.008;
      this.adaptBlendWeight = 0.35;
    } else {
      this.maxNoiseFloorRms = 0.036;
      this.maxOnsetThreshold = 0.078;
      this.onsetMultiplier = 2.05;
      this.sustainRatio = 0.56;
      this.allowSpeakingFloorAdapt = true;
      this.adaptWindowFrames = 40;
      this.adaptMaxFloorCandidate = 0.045;
      this.adaptMaxVarianceRatio = 1.22;
      this.adaptMaxVarianceDelta = 0.008;
      this.adaptBlendWeight = 0.35;
    }
  }

  get onsetThreshold(): number {
    return Math.max(
      this.minOnsetRms,
      Math.min(this.maxOnsetThreshold, this.noiseFloorRms * this.onsetMultiplier)
    );
  }

  get sustainThreshold(): number {
    return Math.max(0.0095, this.onsetThreshold * this.sustainRatio);
  }

  getThresholds(): {
    noiseFloorRms: number;
    onsetThreshold: number;
    sustainThreshold: number;
  } {
    return {
      noiseFloorRms: this.noiseFloorRms,
      onsetThreshold: this.onsetThreshold,
      sustainThreshold: this.sustainThreshold,
    };
  }

  updateAmbientFloor(rms: number): void {
    if (rms < this.noiseFloorRms) {
      const updated = this.noiseFloorRms * 0.85 + rms * 0.15;
      this.noiseFloorRms = Math.max(0.003, Math.min(this.maxNoiseFloorRms, updated));
    } else if (rms < this.sustainThreshold) {
      const updated = this.noiseFloorRms * 0.985 + rms * 0.015;
      this.noiseFloorRms = Math.max(0.003, Math.min(this.maxNoiseFloorRms, updated));
    }
  }

  observeSpeakingFrame(rms: number): void {
    if (!this.allowSpeakingFloorAdapt) return;
    this.speakingWindowFrames++;
    if (rms < this.speakingWindowMinRms) {
      this.speakingWindowMinRms = rms;
    }
    if (rms > this.speakingWindowMaxRms) {
      this.speakingWindowMaxRms = rms;
    }
    if (this.speakingWindowFrames >= this.adaptWindowFrames) {
      const isStationaryNoise =
        this.speakingWindowMinRms > this.noiseFloorRms * 1.05 &&
        this.speakingWindowMinRms < this.adaptMaxFloorCandidate &&
        this.speakingWindowMaxRms <=
          Math.max(
            this.speakingWindowMinRms * this.adaptMaxVarianceRatio,
            this.speakingWindowMinRms + this.adaptMaxVarianceDelta
          );
      if (isStationaryNoise) {
        const updated =
          this.noiseFloorRms * (1 - this.adaptBlendWeight) +
          this.speakingWindowMinRms * this.adaptBlendWeight;
        this.noiseFloorRms = Math.max(0.003, Math.min(this.maxNoiseFloorRms, updated));
      }
      this.speakingWindowFrames = 0;
      this.speakingWindowMinRms = Infinity;
      this.speakingWindowMaxRms = 0;
    }
  }

  resetSpeakingWindow(): void {
    this.speakingWindowFrames = 0;
    this.speakingWindowMinRms = Infinity;
    this.speakingWindowMaxRms = 0;
  }

  reset(): void {
    this.noiseFloorRms = 0.006;
    this.resetSpeakingWindow();
  }
}

export interface LiveVadStreamGateOptions {
  /** Number of 100ms chunks buffered prior to speech onset (default: 6 = 600ms) */
  preRollChunks?: number;
  /** Number of consecutive 100ms silent chunks before pausing stream (default: 14 = 1400ms) */
  hangoverChunks?: number;
  /** Minimum RMS threshold to trigger speech onset (default: 0.016) */
  minOnsetRms?: number;
  /** Audio capture profile affecting noise floor ceiling and anti-lock-on tuning (default: 'standard') */
  captureProfile?: AudioCaptureProfile;
  onForwardChunk: (base64Pcm: string, rms: number) => void;
  onSilencePause: () => void;
  onGateStateChange?: (isSpeaking: boolean, savedPercent: number) => void;
}

/**
 * Client-side adaptive VAD gate for Gemini Transcribe Live 1 mode.
 * Preserves 100% character-by-character live streaming during speech (with 600ms pre-roll
 * so opening consonants are never clipped) while dropping silent intervals and proactively
 * flushing server VAD on 1400ms natural pauses.
 */
export class LiveVadStreamGate {
  private readonly preRollMax: number;
  private readonly hangoverMax: number;
  private readonly tracker: AdaptiveThresholdTracker;
  private readonly onForwardChunk: (base64Pcm: string, rms: number) => void;
  private readonly onSilencePause: () => void;
  private readonly onGateStateChange?: (isSpeaking: boolean, savedPercent: number) => void;

  private preRollBuffer: Array<{ base64Pcm: string; rms: number }> = [];
  private recentHangoverBuffer: Array<{ base64Pcm: string; rms: number }> = [];
  private isSpeaking = false;
  private trailingSilenceChunks = 0;
  private totalChunks = 0;
  private forwardedChunks = 0;

  constructor(options: LiveVadStreamGateOptions) {
    this.preRollMax = options.preRollChunks ?? 6;
    this.hangoverMax = options.hangoverChunks ?? 14;
    this.tracker = new AdaptiveThresholdTracker(
      options.minOnsetRms ?? 0.016,
      options.captureProfile ?? 'standard'
    );
    this.onForwardChunk = options.onForwardChunk;
    this.onSilencePause = options.onSilencePause;
    this.onGateStateChange = options.onGateStateChange;
  }

  processChunk(chunk: { base64Pcm: string; rms: number }): void {
    this.totalChunks++;

    if (this.isSpeaking) {
      this.tracker.observeSpeakingFrame(chunk.rms);
      this.forwardedChunks++;
      this.onForwardChunk(chunk.base64Pcm, chunk.rms);

      if (chunk.rms >= this.tracker.sustainThreshold) {
        this.trailingSilenceChunks = 0;
        this.recentHangoverBuffer = [];
      } else {
        this.trailingSilenceChunks++;
        const maxHangoverCache = Math.max(3, this.preRollMax);
        if (this.recentHangoverBuffer.length >= maxHangoverCache) {
          this.recentHangoverBuffer.shift();
        }
        this.recentHangoverBuffer.push(chunk);

        if (this.trailingSilenceChunks >= this.hangoverMax) {
          this.isSpeaking = false;
          this.tracker.resetSpeakingWindow();
          this.trailingSilenceChunks = 0;
          const seedCount = Math.min(
            this.preRollMax,
            3,
            Math.max(0, this.hangoverMax - 2)
          );
          this.preRollBuffer =
            seedCount > 0 ? this.recentHangoverBuffer.slice(-seedCount) : [];
          this.recentHangoverBuffer = [];
          logVadChunk({
            mode: 'live',
            reason: 'silence-pause',
            durationMs: this.hangoverMax * 100,
          });
          this.onSilencePause();
          this.onGateStateChange?.(false, this.getSavedPercent());
        }
      }
      return;
    }

    if (chunk.rms >= this.tracker.onsetThreshold) {
      this.isSpeaking = true;
      this.trailingSilenceChunks = 0;
      this.recentHangoverBuffer = [];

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
        this.preRollBuffer.push(chunk);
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

  /**
   * Clears transient buffers and speaking state during manual pause while keeping
   * cumulative VAD savings counters and adapted noise floor intact.
   */
  pause(): void {
    this.preRollBuffer = [];
    this.recentHangoverBuffer = [];
    this.isSpeaking = false;
    this.trailingSilenceChunks = 0;
    this.tracker.resetSpeakingWindow();
  }

  reset(): void {
    this.preRollBuffer = [];
    this.recentHangoverBuffer = [];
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
  hasOverlapWithPrevious?: boolean;
}

export interface EcoVadSegmenterOptions {
  /** Pre-roll chunks kept before speech onset (default: 6 = 600ms) */
  preRollChunks?: number;
  /** Consecutive silent chunks to cut a finished sentence (default: 15 = 1500ms) */
  pauseCutChunks?: number;
  /** Trailing silent/quiet chunks retained at end of cut utterance (default: 4 = 400ms) */
  trailingPadChunks?: number;
  /** Soft max chunks to cut at a micro-breath pause (default: 140 = 14.0s) */
  softMaxChunks?: number;
  /** Hard max chunks for non-stop speech without breath pauses (default: 200 = 20.0s) */
  hardMaxChunks?: number;
  /** Minimum active voice chunks required to emit an utterance (default: 3 = 300ms, filters isolated clicks) */
  minSpeechActiveChunks?: number;
  /** Minimum RMS threshold to trigger speech onset (default: 0.016) */
  minOnsetRms?: number;
  /** Audio capture profile affecting noise floor ceiling and anti-lock-on tuning (default: 'standard') */
  captureProfile?: AudioCaptureProfile;
  onUtteranceWav: (utterance: EcoUtteranceAudio) => void;
  onActivityChange?: (isSpeaking: boolean, savedPercent: number) => void;
}

interface BufferedPcmFrame {
  pcm16: Int16Array;
  rms: number;
}

/**
 * Local VAD sentence segmenter for Quota-Saver ("超省額度") mode.
 * Slices spoken audio into clean 16kHz mono WAV utterances at natural pauses (1500ms) or 14-20s breath/valley boundaries
 * while discarding silent gaps so Gemini 3.5 Flash-Lite can transcribe + translate reliably in fewer calls.
 */
export class EcoVadSegmenter {
  private readonly preRollMax: number;
  private readonly pauseCutMax: number;
  private readonly trailingPadMax: number;
  private readonly softMaxChunks: number;
  private readonly hardMaxChunks: number;
  private readonly minSpeechActiveChunks: number;
  private readonly tracker: AdaptiveThresholdTracker;
  private readonly onUtteranceWav: (utterance: EcoUtteranceAudio) => void;
  private readonly onActivityChange?: (isSpeaking: boolean, savedPercent: number) => void;

  private preRollFrames: BufferedPcmFrame[] = [];
  private utteranceFrames: BufferedPcmFrame[] = [];
  private utteranceStartOffsetMs = 0;
  private isSpeaking = false;
  private currentUtteranceHasOverlap = false;
  private currentOverlapCount = 0;
  private lastElapsedOffsetMs = 0;
  private speechActiveChunks = 0;
  private trailingSilenceChunks = 0;
  private totalChunks = 0;
  private emittedChunks = 0;

  constructor(options: EcoVadSegmenterOptions) {
    this.preRollMax = options.preRollChunks ?? 6;
    this.pauseCutMax = options.pauseCutChunks ?? 15;
    this.trailingPadMax = options.trailingPadChunks ?? 4;
    this.softMaxChunks = options.softMaxChunks ?? 140;
    this.hardMaxChunks = options.hardMaxChunks ?? 200;
    this.minSpeechActiveChunks = options.minSpeechActiveChunks ?? 3;
    this.tracker = new AdaptiveThresholdTracker(
      options.minOnsetRms ?? 0.016,
      options.captureProfile ?? 'standard'
    );
    this.onUtteranceWav = options.onUtteranceWav;
    this.onActivityChange = options.onActivityChange;
  }

  processChunk(chunk: { pcm16: Int16Array; rms: number }, elapsedOffsetMs: number): void {
    this.lastElapsedOffsetMs = elapsedOffsetMs;
    this.totalChunks++;

    if (!this.isSpeaking) {
      if (chunk.rms >= this.tracker.onsetThreshold) {
        let preActive = 0;
        for (const frame of this.preRollFrames) {
          if (frame.rms >= this.tracker.sustainThreshold) {
            preActive++;
          }
        }
        this.isSpeaking = true;
        const preCount = this.preRollFrames.length;
        this.utteranceStartOffsetMs = Math.max(0, elapsedOffsetMs - (preCount + 1) * 100);
        this.utteranceFrames = [
          ...this.preRollFrames,
          { pcm16: chunk.pcm16, rms: chunk.rms },
        ];
        this.preRollFrames = [];
        this.currentUtteranceHasOverlap = false;
        this.currentOverlapCount = 0;
        this.speechActiveChunks = 1 + preActive;
        this.trailingSilenceChunks = 0;
        this.onActivityChange?.(true, this.getSavedPercent());
      } else {
        this.tracker.updateAmbientFloor(chunk.rms);
        if (this.preRollMax > 0) {
          if (this.preRollFrames.length >= this.preRollMax) {
            this.preRollFrames.shift();
          }
          this.preRollFrames.push({ pcm16: chunk.pcm16, rms: chunk.rms });
        }
        if (this.totalChunks % 8 === 0) {
          this.onActivityChange?.(false, this.getSavedPercent());
        }
      }
      return;
    }

    this.tracker.observeSpeakingFrame(chunk.rms);
    this.utteranceFrames.push({ pcm16: chunk.pcm16, rms: chunk.rms });
    if (chunk.rms >= this.tracker.sustainThreshold) {
      this.speechActiveChunks++;
      this.trailingSilenceChunks = 0;
    } else {
      this.trailingSilenceChunks++;
    }

    // 1. Natural sentence pause (1500ms silence default, retaining 400ms trailing pad and seeding pre-roll)
    if (this.trailingSilenceChunks >= this.pauseCutMax) {
      const effectiveTrailingPad = Math.min(
        this.trailingPadMax,
        Math.max(2, this.pauseCutMax - 2)
      );
      const excessSilence = Math.max(
        0,
        this.trailingSilenceChunks - effectiveTrailingPad
      );
      const trimmed =
        excessSilence > 0
          ? this.utteranceFrames.slice(0, this.utteranceFrames.length - excessSilence)
          : this.utteranceFrames;

      const didEmit =
        this.speechActiveChunks >= this.minSpeechActiveChunks && trimmed.length > 0;
      if (didEmit) {
        this.emitSegment(
          trimmed,
          this.utteranceStartOffsetMs,
          this.currentUtteranceHasOverlap,
          this.currentOverlapCount,
          'pause-cut'
        );
      }

      if (this.preRollMax > 0) {
        const seedCount = didEmit
          ? Math.min(
              this.preRollMax,
              excessSilence > 0
                ? excessSilence
                : Math.min(2, this.trailingSilenceChunks)
            )
          : Math.min(this.preRollMax, this.trailingSilenceChunks);
        this.preRollFrames =
          seedCount > 0 ? this.utteranceFrames.slice(-seedCount) : [];
      } else {
        this.preRollFrames = [];
      }

      this.isSpeaking = false;
      this.tracker.resetSpeakingWindow();
      this.utteranceFrames = [];
      this.currentUtteranceHasOverlap = false;
      this.currentOverlapCount = 0;
      this.speechActiveChunks = 0;
      this.trailingSilenceChunks = 0;
      this.onActivityChange?.(false, this.getSavedPercent());
      return;
    }

    // 2. Soft breath cut on long continuous speech (>= 14.0s default with 200-300ms micro-pause):
    // Stay in speaking state carrying breath frames so soft continuation words are never dropped.
    const midpoint = Math.min(
      this.softMaxChunks + 15,
      Math.floor((this.softMaxChunks + this.hardMaxChunks) / 2)
    );
    const softMinPause = this.utteranceFrames.length >= midpoint ? 2 : 3;
    if (
      this.utteranceFrames.length >= this.softMaxChunks &&
      this.trailingSilenceChunks >= softMinPause
    ) {
      if (this.speechActiveChunks >= this.minSpeechActiveChunks) {
        this.emitSegment(
          this.utteranceFrames,
          this.utteranceStartOffsetMs,
          this.currentUtteranceHasOverlap,
          this.currentOverlapCount,
          'soft-breath'
        );
      }
      const carryCount = Math.min(3, this.trailingSilenceChunks);
      const carryOver = this.utteranceFrames.slice(-carryCount);
      this.utteranceStartOffsetMs = Math.max(
        0,
        elapsedOffsetMs - carryOver.length * 100
      );
      this.utteranceFrames = [...carryOver];
      this.currentUtteranceHasOverlap = false;
      this.currentOverlapCount = carryOver.length;
      this.speechActiveChunks = 0;
      this.trailingSilenceChunks = carryOver.length;
      return;
    }

    // 3. Hard ceiling for rapid non-stop speech (>= 20.0s default with zero pause): split at lowest-energy valley with overlap
    if (this.utteranceFrames.length >= this.hardMaxChunks) {
      const len = this.utteranceFrames.length;
      const searchWindow = Math.min(25, Math.floor(len * 0.25));
      const minEndMargin = Math.min(4, Math.floor(len * 0.1));
      const searchStart = Math.max(2, len - searchWindow);
      const searchEnd = Math.max(searchStart, len - minEndMargin - 1);

      let valleyIdx = Math.max(1, len - 3);
      if (len > 6 && searchEnd > searchStart) {
        let bestScore = Infinity;
        for (let i = searchStart; i < searchEnd; i++) {
          const score =
            this.utteranceFrames[i].rms + this.utteranceFrames[i + 1].rms;
          if (score <= bestScore) {
            bestScore = score;
            valleyIdx = i;
          }
        }
      }

      const emitEnd = Math.min(len, valleyIdx + 3);
      const nextStart = Math.max(0, Math.min(valleyIdx - 1, emitEnd - 2));
      const toEmit = this.utteranceFrames.slice(0, emitEnd);
      const remaining = this.utteranceFrames.slice(nextStart);

      if (
        this.speechActiveChunks >= this.minSpeechActiveChunks &&
        toEmit.length > 0
      ) {
        this.emitSegment(
          toEmit,
          this.utteranceStartOffsetMs,
          this.currentUtteranceHasOverlap,
          this.currentOverlapCount,
          'hard-cap'
        );
      }

      this.utteranceStartOffsetMs = Math.max(
        0,
        elapsedOffsetMs - remaining.length * 100
      );
      this.utteranceFrames = [...remaining];
      this.currentUtteranceHasOverlap = true;
      this.currentOverlapCount = Math.max(0, emitEnd - nextStart);

      let activeCount = 0;
      let trailSilence = 0;
      for (const frame of remaining) {
        if (frame.rms >= this.tracker.sustainThreshold) {
          activeCount++;
          trailSilence = 0;
        } else {
          trailSilence++;
        }
      }
      this.speechActiveChunks = activeCount;
      this.trailingSilenceChunks = trailSilence;
    }
  }

  /**
   * Flushes any trailing spoken audio immediately when the user presses Stop.
   */
  flushRemaining(): void {
    if (this.isSpeaking && this.utteranceFrames.length > 0) {
      const effectiveTrailingPad = Math.min(
        this.trailingPadMax,
        Math.max(2, this.pauseCutMax - 2)
      );
      const excessSilence = Math.max(
        0,
        this.trailingSilenceChunks - effectiveTrailingPad
      );
      const trimmed =
        excessSilence > 0
          ? this.utteranceFrames.slice(0, this.utteranceFrames.length - excessSilence)
          : this.utteranceFrames;

      if (this.speechActiveChunks >= 1 && trimmed.length > 0) {
        this.emitSegment(
          trimmed,
          this.utteranceStartOffsetMs,
          this.currentUtteranceHasOverlap,
          this.currentOverlapCount,
          'flush-remaining'
        );
      }
    } else if (!this.isSpeaking && this.preRollFrames.length > 0) {
      let softActive = 0;
      for (const frame of this.preRollFrames) {
        if (frame.rms >= this.tracker.sustainThreshold) {
          softActive++;
        }
      }
      if (softActive >= this.minSpeechActiveChunks) {
        const startOffset = Math.max(
          0,
          this.lastElapsedOffsetMs - this.preRollFrames.length * 100
        );
        this.emitSegment(this.preRollFrames, startOffset, false, 0, 'flush-preroll');
      }
    }

    this.isSpeaking = false;
    this.tracker.resetSpeakingWindow();
    this.utteranceFrames = [];
    this.preRollFrames = [];
    this.currentUtteranceHasOverlap = false;
    this.currentOverlapCount = 0;
    this.speechActiveChunks = 0;
    this.trailingSilenceChunks = 0;
    this.onActivityChange?.(false, this.getSavedPercent());
  }

  private emitSegment(
    frames: BufferedPcmFrame[],
    startOffsetMs: number,
    hasOverlapWithPrevious: boolean,
    overlapCount: number,
    reason: string
  ): void {
    this.emittedChunks += Math.max(0, frames.length - overlapCount);
    const wavBase64 = encodePcmChunksToWavBase64(
      frames.map((f) => f.pcm16),
      16000,
      { normalizeQuiet: true }
    );
    const durationMs = frames.length * 100;
    logVadChunk({
      mode: 'eco',
      reason,
      durationMs,
      wavBytes: Math.floor((wavBase64.length * 3) / 4),
      overlap: hasOverlapWithPrevious,
    });
    this.onUtteranceWav({
      wavBase64,
      startOffsetMs,
      durationMs,
      ...(hasOverlapWithPrevious ? { hasOverlapWithPrevious: true } : {}),
    });
  }

  getSavedPercent(): number {
    if (this.totalChunks === 0) return 0;
    const bufferedUnique = this.isSpeaking
      ? Math.max(0, this.utteranceFrames.length - this.currentOverlapCount)
      : 0;
    const activePlusBuffered = this.emittedChunks + bufferedUnique;
    const skipped = Math.max(0, this.totalChunks - activePlusBuffered);
    return Math.round((skipped / this.totalChunks) * 100);
  }

  getStats(): VadStats {
    const bufferedUnique = this.isSpeaking
      ? Math.max(0, this.utteranceFrames.length - this.currentOverlapCount)
      : 0;
    const forwardedChunks = this.emittedChunks + bufferedUnique;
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
    this.preRollFrames = [];
    this.utteranceFrames = [];
    this.utteranceStartOffsetMs = 0;
    this.isSpeaking = false;
    this.currentUtteranceHasOverlap = false;
    this.currentOverlapCount = 0;
    this.lastElapsedOffsetMs = 0;
    this.speechActiveChunks = 0;
    this.trailingSilenceChunks = 0;
    this.totalChunks = 0;
    this.emittedChunks = 0;
    this.tracker.reset();
  }
}
