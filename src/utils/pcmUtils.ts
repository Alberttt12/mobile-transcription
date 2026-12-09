/**
 * Downsamples Float32 mono audio from arbitrary hardware sampleRate (e.g. 48000 / 44100 Hz)
 * to 16000 Hz Int16 little-endian PCM and computes RMS audio level.
 */
export function downsampleTo16kInt16(
  inputBuffer: Float32Array,
  inputSampleRate: number,
  targetSampleRate = 16000
): { pcm16: Int16Array; rms: number } {
  if (inputBuffer.length === 0) {
    return { pcm16: new Int16Array(0), rms: 0 };
  }

  let sumSquares = 0;
  for (let i = 0; i < inputBuffer.length; i++) {
    const s = inputBuffer[i];
    sumSquares += s * s;
  }
  const rms = Math.min(1, Math.sqrt(sumSquares / inputBuffer.length) * 3.2);

  if (inputSampleRate === targetSampleRate) {
    const pcm16 = new Int16Array(inputBuffer.length);
    for (let i = 0; i < inputBuffer.length; i++) {
      const clamped = Math.max(-1, Math.min(1, inputBuffer[i]));
      pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    }
    return { pcm16, rms };
  }

  const ratio = inputSampleRate / targetSampleRate;
  const outputLength = Math.max(1, Math.round(inputBuffer.length / ratio));
  const pcm16 = new Int16Array(outputLength);

  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < outputLength) {
    const nextOffsetBuffer = Math.min(
      inputBuffer.length,
      Math.round((offsetResult + 1) * ratio)
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i++) {
      accum += inputBuffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : inputBuffer[Math.min(offsetBuffer, inputBuffer.length - 1)];
    const clamped = Math.max(-1, Math.min(1, sample));
    pcm16[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }

  return { pcm16, rms };
}

/**
 * Encodes Int16Array buffer (little-endian) to Base64 string for Gemini Live API audio/pcm;rate=16000.
 */
export function int16ToBase64(pcm16: Int16Array): string {
  const bytes = new Uint8Array(pcm16.buffer, pcm16.byteOffset, pcm16.byteLength);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

/**
 * Formats elapsed milliseconds into [MM:SS] or [HH:MM:SS] timestamp string.
 */
export function formatElapsedTimestamp(ms: number): string {
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  const mm = String(minutes).padStart(2, '0');
  const ss = String(seconds).padStart(2, '0');
  if (hours > 0) {
    const hh = String(hours).padStart(2, '0');
    return `${hh}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}
