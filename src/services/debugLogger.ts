const RPM_WINDOW_MS = 60_000;
const MAX_DEBUG_LOG_ENTRIES = 200;
const requestTimestamps: number[] = [];
const debugLogEntries: string[] = [];

function formatLogTimestamp(date = new Date()): string {
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  const ss = String(date.getSeconds()).padStart(2, '0');
  const ms = String(date.getMilliseconds()).padStart(3, '0');
  return `${hh}:${mm}:${ss}.${ms}`;
}

function recordLogLine(line: string): void {
  if (debugLogEntries.length >= MAX_DEBUG_LOG_ENTRIES) {
    debugLogEntries.shift();
  }
  debugLogEntries.push(`[${formatLogTimestamp()}] ${line}`);
}

export function getDebugLogs(): string[] {
  return [...debugLogEntries];
}

export function formatDebugLogs(): string {
  return debugLogEntries.join('\n');
}

export function clearDebugLogs(): void {
  debugLogEntries.length = 0;
}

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
 * Clears rolling RPM metrics and debug log ring buffer for deterministic unit tests.
 */
export function resetDebugMetricsForTests(): void {
  requestTimestamps.length = 0;
  debugLogEntries.length = 0;
}

export function logAudioCapture(
  event: string,
  details?: Record<string, unknown>
): void {
  let line = `[FlashNote][Audio] ${event}`;
  if (details && Object.keys(details).length > 0) {
    const kv = Object.entries(details)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => `${k}=${String(v)}`)
      .join(' ');
    if (kv) {
      line += ` ${kv}`;
    }
  }
  recordLogLine(line);
  console.debug(line);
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
  const line = `[FlashNote][VAD] ${parts.join(' ')}`;
  recordLogLine(line);
  console.debug(line);
}

export function logLiveEvent(
  message: string,
  details?: Record<string, unknown>
): void {
  let line = `[FlashNote][Live] ${message}`;
  if (details && Object.keys(details).length > 0) {
    const kv = Object.entries(details)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => `${k}=${String(v)}`)
      .join(' ');
    if (kv) {
      line += ` ${kv}`;
    }
  }
  recordLogLine(line);
  console.debug(line);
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
  const line = `[FlashNote][Commit] ${parts.join(' ')}`;
  recordLogLine(line);
  console.debug(line);
}

export function logBatchDispatch(info: {
  segmentCount: number;
  totalChars: number;
  reason: string;
  ids: string[];
}): void {
  const line = `[FlashNote][Batch] reason=${info.reason} count=${info.segmentCount} chars=${info.totalChars} ids=${info.ids.join(',')}`;
  recordLogLine(line);
  console.debug(line);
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
  recordLogLine(line);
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
  const line = `[FlashNote][Retry] ${parts.join(' ')}`;
  recordLogLine(line);
  console.warn(line);
}
