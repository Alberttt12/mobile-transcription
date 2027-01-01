import { afterEach, describe, expect, it, vi } from 'vitest';
import { getAudioCaptureProfileConfig } from '../services/audioCapture';
import {
  clearDebugLogs,
  formatDebugLogs,
  getDebugLogs,
  logAudioCapture,
  resetDebugMetricsForTests,
} from '../services/debugLogger';
import { loadAppSettings, saveAppSettings } from '../services/storage';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import { AdaptiveMicGain, BiquadHighPassFilter } from '../utils/pcmUtils';

function sineRms(freqHz: number, sampleRate: number, filter?: BiquadHighPassFilter): number {
  const warmup = sampleRate; // 1s settle
  const measure = sampleRate; // 1s measure
  let sumSq = 0;
  for (let i = 0; i < warmup + measure; i++) {
    const raw = 0.5 * Math.sin((2 * Math.PI * freqHz * i) / sampleRate);
    const out = filter ? filter.processSample(raw, sampleRate) : raw;
    if (i >= warmup) {
      sumSq += out * out;
    }
  }
  return Math.sqrt(sumSq / measure);
}

describe('Train PA Broadcast Regression Protections', () => {
  afterEach(() => {
    resetDebugMetricsForTests();
    vi.restoreAllMocks();
  });

  it('BiquadHighPassFilter (130Hz) strongly attenuates 50Hz train rumble while preserving 1kHz PA speech', () => {
    const raw50 = sineRms(50, 16000);
    const filtered50 = sineRms(50, 16000, new BiquadHighPassFilter(130));
    const atten50Db = 20 * Math.log10(filtered50 / raw50);
    expect(atten50Db).toBeLessThan(-12);

    const raw1k = sineRms(1000, 16000);
    const filtered1k = sineRms(1000, 16000, new BiquadHighPassFilter(130));
    const atten1kDb = 20 * Math.log10(filtered1k / raw1k);
    expect(atten1kDb).toBeGreaterThan(-0.5);
  });

  it('AdaptiveMicGain broadcast mode ramps smoothly per sample and boosts low-SNR PA frames without pumping', () => {
    const gain = new AdaptiveMicGain({ mode: 'broadcast' });
    const makeFrame = (amp: number) => {
      const out = new Int16Array(1600);
      for (let i = 0; i < out.length; i++) {
        out[i] = Math.round(amp * Math.sin((2 * Math.PI * 400 * i) / 16000));
      }
      return out;
    };

    // First frame starts ramping smoothly from 1.0x rather than jumping abruptly at sample 0
    const frame = makeFrame(500);
    const first = gain.process(frame, 0.02);
    expect(first.gain).toBeGreaterThan(1.2);
    // Sample 1 is near unity gain (no hard step jump at chunk start)
    expect(Math.abs(first.pcm16[1] - frame[1])).toBeLessThanOrEqual(5);

    // Sustained cabin noise in 0.045..0.085 range must NEVER trigger 0.045/0.065 oscillation
    const gains: number[] = [];
    for (let i = 0; i < 200; i++) {
      const rms = 0.055 + (i % 10 < 5 ? 0 : 0.005);
      const res = gain.process(frame, rms);
      if (i >= 40) gains.push(res.gain);
    }
    expect(Math.max(...gains) - Math.min(...gains)).toBeLessThan(0.2);

    // Low-SNR (+2 dB) announcement above ambient noise still receives smooth leveling
    const paRes = gain.process(frame, 0.07);
    expect(paRes.gain).toBeGreaterThan(1.1);
  });

  it('keeps 100% of +2 dB compressed train PA announcement open through broadcast VAD and does not self-deafen in standard mode', () => {
    const chunk = new Int16Array(1600).fill(500);

    let broadcastForwarded = 0;
    const broadcastGate = new LiveVadStreamGate({
      captureProfile: 'broadcast',
      onForwardChunk: () => {
        broadcastForwarded++;
      },
      onSilencePause: () => {},
    });
    const broadcastEmitted: Array<{ durationMs: number }> = [];
    const broadcastEco = new EcoVadSegmenter({
      captureProfile: 'broadcast',
      onUtteranceWav: (u) => broadcastEmitted.push({ durationMs: u.durationMs }),
    });

    const standardGate = new LiveVadStreamGate({
      captureProfile: 'standard',
      onForwardChunk: () => {},
      onSilencePause: () => {},
    });

    // 20s cruising train rumble (rms ~ 0.055)
    for (let i = 0; i < 200; i++) {
      const rms = 0.055 + (i % 2 === 0 ? -0.002 : 0.002);
      broadcastGate.processChunk({ base64Pcm: 'noise', rms });
      broadcastEco.processChunk({ pcm16: chunk, rms }, (i + 1) * 100);
      standardGate.processChunk({ base64Pcm: 'noise', rms });
    }

    const beforePaForwarded = broadcastForwarded;
    // 8s compressed +2 dB PA announcement (0.055 -> 0.072)
    for (let i = 0; i < 80; i++) {
      const rms = 0.068 + (i % 4 < 2 ? -0.003 : 0.004);
      broadcastGate.processChunk({ base64Pcm: 'pa', rms });
      broadcastEco.processChunk({ pcm16: chunk, rms }, 20000 + (i + 1) * 100);
      standardGate.processChunk({ base64Pcm: 'pa', rms });
    }

    expect(broadcastForwarded - beforePaForwarded).toBe(80);
    expect(broadcastGate.getStats().isSpeaking).toBe(true);
    expect(broadcastEco.getStats().isSpeaking).toBe(true);
    expect(standardGate.getStats().isSpeaking).toBe(true);

    broadcastEco.flushRemaining();
    expect(broadcastEmitted.length).toBeGreaterThanOrEqual(1);
  });

  it('persists audioCaptureProfile and maps standard vs broadcast capture configs properly', () => {
    expect(getAudioCaptureProfileConfig('standard')).toEqual({
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      highPassCutoffHz: 90,
      useSoftwareLeveler: false,
    });
    expect(getAudioCaptureProfileConfig('broadcast')).toEqual({
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      highPassCutoffHz: 130,
      useSoftwareLeveler: true,
    });

    const defaults = loadAppSettings();
    saveAppSettings({ ...defaults, audioCaptureProfile: 'broadcast' });
    expect(loadAppSettings().audioCaptureProfile).toBe('broadcast');
    saveAppSettings({ ...defaults, audioCaptureProfile: 'standard' });
    expect(loadAppSettings().audioCaptureProfile).toBe('standard');
  });

  it('buffers audio telemetry in debugLogger ring buffer capped at 200 entries', () => {
    clearDebugLogs();
    expect(getDebugLogs()).toHaveLength(0);

    for (let i = 0; i < 230; i++) {
      logAudioCapture('telemetry', { seq: i, profile: 'broadcast', outDb: '-22.0' });
    }

    const logs = getDebugLogs();
    expect(logs).toHaveLength(200);
    expect(logs[0]).toContain('seq=30');
    expect(logs[199]).toContain('seq=229');
    expect(formatDebugLogs()).toContain('[FlashNote][Audio] telemetry seq=229');

    clearDebugLogs();
    expect(getDebugLogs()).toHaveLength(0);
  });
});
