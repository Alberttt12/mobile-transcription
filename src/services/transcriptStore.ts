import type { TranscriptSegment } from '../types/recording';
import { logBatchDispatch } from './debugLogger';

const SENTENCE_END_REGEX = /[.!?。？！]["'”’」』]?\s*$/;

/**
 * Append-only, idempotent commit helper for finalized transcript segments.
 * Existing finalized segments are never modified or overwritten.
 */
export function appendCommittedSegment(
  prev: TranscriptSegment[],
  segment: TranscriptSegment
): TranscriptSegment[] {
  if (prev.some((s) => s.id === segment.id)) {
    return prev;
  }
  return [...prev, segment];
}

export type SegmentTranslationPatch = Partial<
  Pick<
    TranscriptSegment,
    | 'translatedText'
    | 'translationStatus'
    | 'translationError'
    | 'retryInfo'
    | 'detectedLanguage'
  >
>;

/**
 * Updates only the segment matching `segmentId`, never mutating `id` or `verbatimText`.
 * Prevents out-of-order / stale async responses from overwriting an already-finalized translation
 * unless `allowOverwriteDone` is explicitly set (e.g. manual retry).
 */
export function patchSegmentById(
  prev: TranscriptSegment[],
  segmentId: string,
  patch: SegmentTranslationPatch,
  options?: { allowOverwriteDone?: boolean }
): TranscriptSegment[] {
  let changed = false;
  const next = prev.map((seg) => {
    if (seg.id !== segmentId) return seg;
    if (
      !options?.allowOverwriteDone &&
      seg.translationStatus === 'done' &&
      seg.translatedText.trim().length > 0
    ) {
      return seg;
    }
    changed = true;
    return {
      ...seg,
      ...patch,
      id: seg.id,
      verbatimText: seg.verbatimText,
    };
  });
  return changed ? next : prev;
}

/**
 * Inserts or updates an Eco-mode segment while keeping segments ordered by `getOrderKey`.
 */
export function upsertEcoSegmentSorted(
  prev: TranscriptSegment[],
  segment: TranscriptSegment,
  getOrderKey: (seg: TranscriptSegment) => number
): TranscriptSegment[] {
  const idx = prev.findIndex((s) => s.id === segment.id);
  const next =
    idx >= 0
      ? prev.map((s) => (s.id === segment.id ? segment : s))
      : [...prev, segment];
  return next.sort((a, b) => getOrderKey(a) - getOrderKey(b));
}

/**
 * Guards against re-translating empty, audio-retry-pending, or already finalized segments.
 */
export function shouldTranslateSegment(
  segment: TranscriptSegment,
  options?: { force?: boolean }
): boolean {
  if (!segment.verbatimText.trim() || segment.audioRetryPending) {
    return false;
  }
  if (
    !options?.force &&
    segment.translationStatus === 'done' &&
    segment.translatedText.trim().length > 0
  ) {
    return false;
  }
  return true;
}

export type BatchDispatchReason =
  | 'sentence'
  | 'size'
  | 'debounce'
  | 'max-wait'
  | 'flush';

export interface TranslationBatchSchedulerOptions {
  /** Wait window after the last committed segment before flushing (default: 2500ms) */
  debounceMs?: number;
  /** Maximum time a segment can sit buffered before forced flush (default: 6000ms) */
  maxWaitMs?: number;
  /** Minimum total chars to flush immediately on sentence-ending punctuation (default: 100) */
  minSentenceFlushChars?: number;
  /** Character count ceiling that triggers immediate flush (default: 220) */
  maxBatchChars?: number;
  /** Segment count ceiling that triggers immediate flush (default: 3) */
  maxBatchSize?: number;
  /** Optional predicate; when true, holds back early sentence flushes so segments coalesce into larger batches */
  isQueueBusy?: () => boolean;
  onDispatchBatch: (
    segments: TranscriptSegment[],
    reason: BatchDispatchReason
  ) => void;
}

/**
 * Coalesces finalized live transcript segments into larger, sentence-aligned translation batches
 * so Gemini Free Tier (~15 RPM) receives fewer, higher-context API requests.
 */
export class TranslationBatchScheduler {
  private readonly debounceMs: number;
  private readonly maxWaitMs: number;
  private readonly minSentenceFlushChars: number;
  private readonly maxBatchChars: number;
  private readonly maxBatchSize: number;
  private readonly isQueueBusy?: () => boolean;
  private readonly onDispatchBatch: (
    segments: TranscriptSegment[],
    reason: BatchDispatchReason
  ) => void;

  private pending: TranscriptSegment[] = [];
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;
  private maxWaitTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(options: TranslationBatchSchedulerOptions) {
    this.debounceMs = options.debounceMs ?? 2500;
    this.maxWaitMs = options.maxWaitMs ?? 6000;
    this.minSentenceFlushChars = options.minSentenceFlushChars ?? 100;
    this.maxBatchChars = options.maxBatchChars ?? 220;
    this.maxBatchSize = Math.max(1, options.maxBatchSize ?? 3);
    this.isQueueBusy = options.isQueueBusy;
    this.onDispatchBatch = options.onDispatchBatch;
  }

  enqueue(segment: TranscriptSegment): void {
    if (this.pending.some((s) => s.id === segment.id)) {
      return;
    }
    this.pending.push(segment);

    const totalChars = this.getTotalChars();
    if (
      this.pending.length >= this.maxBatchSize ||
      totalChars >= this.maxBatchChars
    ) {
      this.flushNow('size');
      return;
    }

    if (
      !this.isQueueBusy?.() &&
      totalChars >= this.minSentenceFlushChars &&
      SENTENCE_END_REGEX.test(segment.verbatimText.trim())
    ) {
      this.flushNow('sentence');
      return;
    }

    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer);
    }
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = null;
      this.flushNow('debounce');
    }, this.debounceMs);

    if (!this.maxWaitTimer) {
      this.maxWaitTimer = setTimeout(() => {
        this.maxWaitTimer = null;
        this.flushNow('max-wait');
      }, this.maxWaitMs);
    }
  }

  flushNow(reason: BatchDispatchReason = 'flush'): void {
    this.clearTimers();
    if (this.pending.length === 0) return;

    const batch = this.pending.splice(0, this.pending.length);
    const totalChars = batch.reduce(
      (sum, seg) => sum + seg.verbatimText.length,
      0
    );
    logBatchDispatch({
      segmentCount: batch.length,
      totalChars,
      reason,
      ids: batch.map((s) => s.id),
    });
    this.onDispatchBatch(batch, reason);
  }

  clear(): void {
    this.clearTimers();
    this.pending = [];
  }

  get pendingCount(): number {
    return this.pending.length;
  }

  private getTotalChars(): number {
    return this.pending.reduce((sum, seg) => sum + seg.verbatimText.length, 0);
  }

  private clearTimers(): void {
    if (this.debounceTimer) {
      clearTimeout(this.debounceTimer);
      this.debounceTimer = null;
    }
    if (this.maxWaitTimer) {
      clearTimeout(this.maxWaitTimer);
      this.maxWaitTimer = null;
    }
  }
}
