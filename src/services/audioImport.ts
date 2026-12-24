import { BoxcarDownsampler16k } from '../utils/pcmUtils';
import { encodePcmChunksToWavBase64 } from './audioCapture';

export const MAX_IMPORT_AUDIO_BYTES = 50 * 1024 * 1024; // 50 MB
export const MAX_RAW_FALLBACK_BYTES = 15 * 1024 * 1024; // 15 MB

export interface ImportedAudioChunk {
  wavBase64: string;
  startOffsetMs: number;
  durationMs: number;
  mimeType: string;
}

export interface SliceAudioOptions {
  minChunkSec?: number;
  targetChunkSec?: number;
  maxChunkSec?: number;
  silenceRmsThreshold?: number;
}

/**
 * Averages one or more channel Float32 arrays into a single mono channel buffer.
 */
export function mixToMonoFloat32(channels: ReadonlyArray<Float32Array>): Float32Array {
  if (channels.length === 0) {
    return new Float32Array(0);
  }
  if (channels.length === 1) {
    return channels[0];
  }
  const length = channels[0].length;
  const mono = new Float32Array(length);
  const inv = 1 / channels.length;
  for (let ch = 0; ch < channels.length; ch++) {
    const data = channels[ch];
    const limit = Math.min(length, data.length);
    for (let i = 0; i < limit; i++) {
      mono[i] += data[i] * inv;
    }
  }
  return mono;
}

/**
 * Infers an audio MIME type from the browser File.type or filename extension.
 */
export function inferAudioMimeType(fileName: string, rawType?: string): string {
  const normalizedType = (rawType ?? '').trim().toLowerCase();
  if (normalizedType.startsWith('audio/')) {
    return normalizedType;
  }
  const lowerName = fileName.trim().toLowerCase();
  if (lowerName.endsWith('.mp3')) return 'audio/mpeg';
  if (lowerName.endsWith('.m4a') || lowerName.endsWith('.mp4')) return 'audio/mp4';
  if (lowerName.endsWith('.wav')) return 'audio/wav';
  if (lowerName.endsWith('.ogg') || lowerName.endsWith('.opus')) return 'audio/ogg';
  if (lowerName.endsWith('.webm')) return 'audio/webm';
  if (lowerName.endsWith('.aac')) return 'audio/aac';
  if (lowerName.endsWith('.flac')) return 'audio/flac';
  return 'audio/mp4';
}

function computePcm16Rms(pcm16: Int16Array, start: number, end: number): number {
  const count = Math.max(0, end - start);
  if (count === 0) return 0;
  let sumSq = 0;
  for (let i = start; i < end; i++) {
    const norm = pcm16[i] / 32768;
    sumSq += norm * norm;
  }
  return Math.sqrt(sumSq / count);
}

/**
 * Slices a mono 16kHz Int16 PCM buffer into 35–55s WAV chunks centered near
 * low-energy silence valleys so offline audio files transcribe cleanly with accurate timestamps.
 */
export function slicePcm16IntoImportChunks(
  pcm16: Int16Array,
  sampleRate = 16000,
  options?: SliceAudioOptions
): ImportedAudioChunk[] {
  if (pcm16.length === 0 || sampleRate <= 0) {
    return [];
  }

  const minChunkSec = options?.minChunkSec ?? 35;
  const targetChunkSec = options?.targetChunkSec ?? 45;
  const maxChunkSec = options?.maxChunkSec ?? 55;
  const silenceRmsThreshold = options?.silenceRmsThreshold ?? 0.003;

  const minSamples = Math.max(sampleRate, Math.round(minChunkSec * sampleRate));
  const targetSamples = Math.max(minSamples, Math.round(targetChunkSec * sampleRate));
  const maxSamples = Math.max(targetSamples, Math.round(maxChunkSec * sampleRate));

  if (pcm16.length <= maxSamples) {
    return [
      {
        wavBase64: encodePcmChunksToWavBase64([pcm16], sampleRate, {
          normalizeQuiet: true,
        }),
        startOffsetMs: 0,
        durationMs: Math.round((pcm16.length / sampleRate) * 1000),
        mimeType: 'audio/wav',
      },
    ];
  }

  const windowSamples = Math.max(1, Math.round(sampleRate * 0.1)); // 100ms valley window
  const chunks: ImportedAudioChunk[] = [];
  let start = 0;

  while (start < pcm16.length) {
    const remaining = pcm16.length - start;
    let end = pcm16.length;

    if (remaining > maxSamples) {
      const searchStart = start + minSamples;
      const searchEnd = Math.min(pcm16.length, start + maxSamples);
      let bestPos = Math.min(searchEnd, start + targetSamples);
      let bestRms = Infinity;

      for (let pos = searchStart; pos + windowSamples <= searchEnd; pos += windowSamples) {
        const winRms = computePcm16Rms(pcm16, pos, pos + windowSamples);
        if (winRms < bestRms) {
          bestRms = winRms;
          bestPos = pos + Math.floor(windowSamples / 2);
        }
      }
      end = Math.min(pcm16.length, Math.max(start + minSamples, bestPos));
    }

    const slice = pcm16.subarray(start, end);
    const sliceRms = computePcm16Rms(pcm16, start, end);
    if (sliceRms >= silenceRmsThreshold) {
      chunks.push({
        wavBase64: encodePcmChunksToWavBase64([slice], sampleRate, {
          normalizeQuiet: true,
        }),
        startOffsetMs: Math.round((start / sampleRate) * 1000),
        durationMs: Math.round((slice.length / sampleRate) * 1000),
        mimeType: 'audio/wav',
      });
    }

    start = end;
  }

  return chunks;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const step = 0x2000;
  for (let i = 0; i < bytes.length; i += step) {
    binary += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(binary);
}

/**
 * Decodes an imported audio file client-side to 16kHz mono WAV chunks for accurate
 * timestamped transcription, falling back to raw base64 inlineData when WebAudio cannot decode.
 */
export async function prepareAudioFileForTranscription(file: File): Promise<{
  chunks: ImportedAudioChunk[];
  durationMs: number;
  usedRawFallback: boolean;
}> {
  if (!file || file.size === 0) {
    throw new Error('所選音檔為空白檔案，請重新選擇。');
  }
  if (file.size > MAX_IMPORT_AUDIO_BYTES) {
    throw new Error('音檔超過 50 MB 上限，請先壓縮或裁切後再匯入。');
  }

  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;

  if (AudioCtx) {
    let audioCtx: AudioContext | null = null;
    try {
      audioCtx = new AudioCtx();
      const decoded = await audioCtx.decodeAudioData(arrayBuffer.slice(0));
      const channels: Float32Array[] = [];
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        channels.push(decoded.getChannelData(ch));
      }
      const mono = mixToMonoFloat32(channels);
      const downsampler = new BoxcarDownsampler16k(16000);
      const pcm16 = downsampler.process(mono, decoded.sampleRate);
      const durationMs = Math.round(decoded.duration * 1000);
      const chunks = slicePcm16IntoImportChunks(pcm16, 16000);
      if (chunks.length === 0) {
        throw new Error('此音檔似乎為純靜音，未偵測到可轉錄內容。');
      }
      return { chunks, durationMs, usedRawFallback: false };
    } catch (err) {
      if (
        err instanceof Error &&
        err.message.includes('似乎為純靜音')
      ) {
        throw err;
      }
      // Fall through to raw inlineData fallback if file size is within safe limit
    } finally {
      if (audioCtx) {
        await audioCtx.close().catch(() => {});
      }
    }
  }

  if (file.size > MAX_RAW_FALLBACK_BYTES) {
    throw new Error(
      '目前瀏覽器無法解碼此音檔格式，且檔案超過 15 MB 原始直傳上限，請先轉為 WAV 或 MP3。'
    );
  }

  return {
    chunks: [
      {
        wavBase64: arrayBufferToBase64(arrayBuffer),
        startOffsetMs: 0,
        durationMs: 0,
        mimeType: inferAudioMimeType(file.name, file.type),
      },
    ],
    durationMs: 0,
    usedRawFallback: true,
  };
}
