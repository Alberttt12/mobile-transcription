const RPM_WINDOW_MS = 60_000;
const requestTimestamps: number[] = [];

function pruneWindow(now: number): void {
  const cutoff = now - RPM_WINDOW_MS;
  while (requestTimestamps.length > 0 && requestTimestamps[0] <= cutoff) {
    requestTimestamps.shift();
  }
}

/**
 * Records an outbound Gemini API request timestamp and returns the current rolling RPM count.
 */
export function recordApiRequestTimestamp(now = Date.now()): number {
  pruneWindow(now);
  requestTimestamps.push(now);
  return requestTimestamps.length;
}

/**
 * Returns the number of Gemini API requests started in the last 60 seconds.
 */
export function getCurrentRpm(now = Date.now()): number {
  pruneWindow(now);
  return requestTimestamps.length;
}

/**
 * Clears rolling RPM metrics for deterministic unit tests.
 */
export function resetDebugMetricsForTests(): void {
  requestTimestamps.length = 0;
}

export function logVadChunk(info: {
  mode: 'eco' | 'live';
  durationMs?: number;
  wavBytes?: number;
  overlap?: boolean;
  reason: string;
}): void {
  const parts = [`mode=${info.mode}`, `reason=${info.reason}`];
  if (info.durationMs !== undefined) parts.push(`dur=${info.durationMs}ms`);
  if (info.wavBytes !== undefined) parts.push(`bytes=${info.wavBytes}`);
  if (info.overlap) parts.push('overlap=true');
  console.debug(`[FlashNote][VAD] ${parts.join(' ')}`);
}

export function logLiveEvent(
  message: string,
  details?: Record<string, unknown>
): void {
  if (details && Object.keys(details).length > 0) {
    const kv = Object.entries(details)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => `${k}=${String(v)}`)
      .join(' ');
    console.debug(`[FlashNote][Live] ${message}${kv ? ` ${kv}` : ''}`);
    return;
  }
  console.debug(`[FlashNote][Live] ${message}`);
}

export function logInterimCommit(info: {
  source:
    | 'server-final'
    | 'reconnect-flush'
    | 'rotation-drain'
    | 'reconnect-exhausted'
    | 'stop-flush'
    | 'app-append';
  chars: number;
  prevInterimChars?: number;
  segmentId?: string;
  totalSegments?: number;
}): void {
  const parts = [`source=${info.source}`, `chars=${info.chars}`];
  if (info.prevInterimChars !== undefined) {
    parts.push(`prevInterim=${info.prevInterimChars}`);
  }
  if (info.segmentId) parts.push(`id=${info.segmentId}`);
  if (info.totalSegments !== undefined) parts.push(`total=${info.totalSegments}`);
  console.debug(`[FlashNote][Commit] ${parts.join(' ')}`);
}

export function logBatchDispatch(info: {
  segmentCount: number;
  totalChars: number;
  reason: string;
  ids: string[];
}): void {
  console.debug(
    `[FlashNote][Batch] reason=${info.reason} count=${info.segmentCount} chars=${info.totalChars} ids=${info.ids.join(',')}`
  );
}

export function logApiResponse(info: {
  model: string;
  op: string;
  status: number | string;
  rpm: number;
  latencyMs: number;
  chars?: number;
  rateLimited?: boolean;
}): void {
  const parts = [
    `op=${info.op}`,
    `model=${info.model}`,
    `status=${info.status}`,
    `rpm=${info.rpm}`,
    `ms=${info.latencyMs}`,
  ];
  if (info.chars !== undefined) parts.push(`chars=${info.chars}`);
  if (info.rateLimited) parts.push('rateLimited=true');

  const numericStatus =
    typeof info.status === 'number' ? info.status : Number(info.status);
  const line = `[FlashNote][API] ${parts.join(' ')}`;
  if (info.rateLimited || info.status === 429 || numericStatus >= 500) {
    console.warn(line);
  } else {
    console.debug(line);
  }
}

export function logRetryEvent(info: {
  model: string;
  op: string;
  attempt: number;
  maxAttempts: number;
  waitMs: number;
  status?: number;
  isRateLimited: boolean;
  reason: string;
}): void {
  const parts = [
    `op=${info.op}`,
    `model=${info.model}`,
    `attempt=${info.attempt}/${info.maxAttempts}`,
    `wait=${info.waitMs}ms`,
  ];
  if (info.status !== undefined) parts.push(`status=${info.status}`);
  if (info.isRateLimited) parts.push('rateLimited=true');
  parts.push(`reason="${info.reason}"`);
  console.warn(`[FlashNote][Retry] ${parts.join(' ')}`);
}
