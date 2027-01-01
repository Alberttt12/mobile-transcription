import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  type GoogleGenAI,
  type LiveCallbacks,
  type LiveConnectParameters,
  type LiveServerMessage,
  type Session,
} from '@google/genai';
import { MobileAudioCapture } from '../services/audioCapture';
import { GeminiLiveTranscriber } from '../services/liveTranscriber';
import { EcoVadSegmenter, LiveVadStreamGate } from '../services/vadEngine';
import { AdaptiveMicGain, RMS_DISPLAY_GAIN } from '../utils/pcmUtils';

function makeInt16Frame(amplitude: number, length = 1600): Int16Array {
  const out = new Int16Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = Math.round(amplitude * Math.sin((2 * Math.PI * 440 * i) / 16000));
  }
  return out;
}

function rawRmsFromInt16(frame: Int16Array): number {
  let sumSq = 0;
  for (let i = 0; i < frame.length; i++) {
    const s = frame[i] / 0x8000;
    sumSq += s * s;
  }
  return Math.min(1, Math.sqrt(sumSq / frame.length) * RMS_DISPLAY_GAIN);
}

describe('AdaptiveMicGain smooth leveler', () => {
  it('passes audio untouched in standard mode so hardware AGC never fights software gain', () => {
    const gain = new AdaptiveMicGain({ mode: 'standard' });
    const quietFrame = makeInt16Frame(175);
    const res = gain.process(quietFrame, 0.012);
    expect(res.gain).toBe(1);
    expect(res.rms).toBe(0.012);
    expect(res.pcm16).toBe(quietFrame);
  });

  it('smoothly boosts quiet speech in broadcast mode, leaves silence unboosted, and prevents loud clipping', () => {
    const gain = new AdaptiveMicGain({ mode: 'broadcast' });

    // Pure room silence (rawRms = 0.002 < 0.004) must remain untouched
    const silence = makeInt16Frame(20);
    const silRes = gain.process(silence, 0.002);
    expect(silRes.gain).toBe(1);
    expect(silRes.rms).toBe(0.002);
    expect(silRes.pcm16).toBe(silence);

    // Distant quiet speech (rawRms = 0.012) smoothly ramps up across frames
    const quietFrame = makeInt16Frame(175);
    const q1 = gain.process(quietFrame, 0.012);
    const q2 = gain.process(quietFrame, 0.012);
    const q3 = gain.process(quietFrame, 0.012);
    expect(q1.gain).toBeGreaterThan(1.5);
    expect(q2.gain).toBeGreaterThan(q1.gain);
    expect(q3.gain).toBeGreaterThan(q2.gain);
    expect(q3.gain).toBeLessThanOrEqual(4.0);
    expect(q3.rms).toBeGreaterThan(0.03);
    expect(q3.pcm16).not.toBe(quietFrame);

    // Loud speech (rawRms = 0.35, peak near ceiling) reduces gain immediately without clipping
    const loudFrame = makeInt16Frame(22000);
    const loudRes = gain.process(loudFrame, 0.35);
    let maxAbs = 0;
    for (let i = 0; i < loudRes.pcm16.length; i++) {
      const abs = Math.abs(loudRes.pcm16[i]);
      if (abs > maxAbs) maxAbs = abs;
    }
    expect(maxAbs).toBeLessThanOrEqual(26000);
  });

  it('levels steady cabin noise smoothly without 0.045/0.065 gain pumping', () => {
    const gain = new AdaptiveMicGain({ mode: 'broadcast' });
    const noiseFrame = makeInt16Frame(900);

    // Warm up leveler over 30 frames (3s) at rms = 0.06
    for (let i = 0; i < 30; i++) {
      gain.process(noiseFrame, 0.06);
    }

    const steadyGains: number[] = [];
    for (let i = 0; i < 100; i++) {
      const rms = 0.06 + (i % 2 === 0 ? -0.002 : 0.002);
      steadyGains.push(gain.process(noiseFrame, rms).gain);
    }
    const minG = Math.min(...steadyGains);
    const maxG = Math.max(...steadyGains);
    expect(maxG - minG).toBeLessThan(0.1);
  });
});

describe('MobileAudioCapture broadcast quiet mic integration', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('boosts quiet Float32 frames in broadcast mode so hasAudibleSignal, LiveVadStreamGate, and EcoVadSegmenter all trigger', async () => {
    const getUserMediaSpy = vi.fn(async () => ({
      getTracks: () => [
        {
          stop: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
        },
      ],
    }));

    const processorRef: {
      current: {
        onaudioprocess: ((e: { inputBuffer: { getChannelData: () => Float32Array } }) => void) | null;
        connect: ReturnType<typeof vi.fn>;
        disconnect: ReturnType<typeof vi.fn>;
      } | null;
    } = { current: null };

    class MockAudioContext {
      sampleRate = 16000;
      state = 'running';
      destination = {};
      audioWorklet = undefined;
      resume = vi.fn(async () => {});
      close = vi.fn(async () => {});
      addEventListener = vi.fn();
      removeEventListener = vi.fn();
      createMediaStreamSource = vi.fn(() => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createGain = vi.fn(() => ({
        gain: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createScriptProcessor = vi.fn(() => {
        const proc = {
          onaudioprocess: null,
          connect: vi.fn(),
          disconnect: vi.fn(),
        };
        processorRef.current = proc;
        return proc;
      });
    }

    const origMediaDevices = navigator.mediaDevices;
    const origAudioCtx = window.AudioContext;
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: getUserMediaSpy },
    });
    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: MockAudioContext,
    });

    try {
      const capture = new MobileAudioCapture();
      const gate = new LiveVadStreamGate({
        captureProfile: 'broadcast',
        onForwardChunk: () => {},
        onSilencePause: () => {},
      });
      const emittedEco: Array<{ durationMs: number }> = [];
      const eco = new EcoVadSegmenter({
        captureProfile: 'broadcast',
        onUtteranceWav: (u) => emittedEco.push({ durationMs: u.durationMs }),
      });

      const chunks: Array<{ rms: number; pcm16: Int16Array }> = [];
      await capture.start(
        (chunk) => {
          chunks.push({ rms: chunk.rms, pcm16: chunk.pcm16 });
          gate.processChunk(chunk);
          eco.processChunk(chunk, chunks.length * 100);
        },
        undefined,
        { captureProfile: 'broadcast' }
      );

      // Quiet normal-distance speech: sine amp 0.005 -> raw rms ≈ 0.0113, amp 0.007 -> raw rms ≈ 0.0158
      const makeQuietFloat = (amp: number) => {
        const f = new Float32Array(1600);
        for (let i = 0; i < f.length; i++) {
          f[i] = amp * Math.sin((2 * Math.PI * 350 * i) / 16000);
        }
        return f;
      };

      const rawQuietA = makeQuietFloat(0.005);
      const rawQuietB = makeQuietFloat(0.007);
      for (let i = 0; i < 6; i++) {
        processorRef.current?.onaudioprocess?.({
          inputBuffer: { getChannelData: () => (i % 2 === 0 ? rawQuietA : rawQuietB) },
        });
      }

      // Raw unboosted rms of 0.005 sine is ~0.0113 (well below old 0.025 threshold)
      expect(rawRmsFromInt16(makeInt16Frame(Math.round(0.005 * 0x7fff)))).toBeLessThan(0.015);
      // Boosted frames must exceed audible fallback threshold and trigger both VAD engines
      expect(chunks[chunks.length - 1].rms).toBeGreaterThan(0.025);
      expect(capture.hasAudibleSignal()).toBe(true);
      expect(gate.getStats().isSpeaking).toBe(true);
      expect(eco.getStats().isSpeaking).toBe(true);

      eco.flushRemaining();
      expect(emittedEco.length).toBe(1);

      await capture.stop();
    } finally {
      Object.defineProperty(navigator, 'mediaDevices', {
        configurable: true,
        value: origMediaDevices,
      });
      Object.defineProperty(window, 'AudioContext', {
        configurable: true,
        value: origAudioCtx,
      });
    }
  });
});

describe('VAD anti-self-deafening for dynamic continuous speech', () => {
  it('keeps LiveVadStreamGate and EcoVadSegmenter sensitive after 12s of oscillating speech (0.04-0.13)', () => {
    let pauses = 0;
    const gate = new LiveVadStreamGate({
      onForwardChunk: () => {},
      onSilencePause: () => {
        pauses++;
      },
    });
    const emitted: Array<{ durationMs: number }> = [];
    const chunk = new Int16Array(1600).fill(500);
    const segmenter = new EcoVadSegmenter({
      onUtteranceWav: (u) => emitted.push({ durationMs: u.durationMs }),
    });

    // 12 seconds (120 x 100ms) of dynamic speech oscillating between 0.04 and 0.13
    for (let i = 0; i < 120; i++) {
      const rms = i % 6 < 3 ? 0.04 : 0.13;
      gate.processChunk({ base64Pcm: 'speech', rms });
      segmenter.processChunk({ pcm16: chunk, rms }, (i + 1) * 100);
    }
    expect(gate.getStats().isSpeaking).toBe(true);
    expect(segmenter.getStats().isSpeaking).toBe(true);

    // 1.6s natural silence pause closes turn cleanly
    for (let i = 0; i < 16; i++) {
      gate.processChunk({ base64Pcm: 'sil', rms: 0.005 });
      segmenter.processChunk({ pcm16: chunk, rms: 0.005 }, (121 + i) * 100);
    }
    expect(pauses).toBe(1);
    expect(gate.getStats().isSpeaking).toBe(false);
    expect(segmenter.getStats().isSpeaking).toBe(false);
    expect(emitted.length).toBeGreaterThanOrEqual(1);

    // Next normal-volume phrase (0.03-0.04) must immediately re-trigger both engines
    gate.processChunk({ base64Pcm: 'resume', rms: 0.03 });
    segmenter.processChunk({ pcm16: chunk, rms: 0.03 }, 14000);
    expect(gate.getStats().isSpeaking).toBe(true);
    expect(segmenter.getStats().isSpeaking).toBe(true);
  });

  it('does not ratchet noiseFloorRms upward on sustained sub-onset soft speech (0.012-0.015)', () => {
    const gate = new LiveVadStreamGate({
      onForwardChunk: () => {},
      onSilencePause: () => {},
    });

    // 200 frames (20s) of soft speech just below onset (0.016)
    for (let i = 0; i < 200; i++) {
      const rms = i % 2 === 0 ? 0.012 : 0.015;
      gate.processChunk({ base64Pcm: 'soft', rms });
    }
    expect(gate.getStats().isSpeaking).toBe(false);

    // Normal soft speech right at default onset (0.017) must still trigger immediately
    gate.processChunk({ base64Pcm: 'onset', rms: 0.017 });
    expect(gate.getStats().isSpeaking).toBe(true);
  });
});

describe('GeminiLiveTranscriber native endpointing and send-error recovery', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('omits realtimeInputConfig.automaticActivityDetection and reconnects after 3 consecutive send errors', async () => {
    vi.useFakeTimers();
    const connectConfigs: LiveConnectParameters[] = [];
    const callbacksList: LiveCallbacks[] = [];
    let sendCallsSession1 = 0;
    let sendCallsSession2 = 0;

    const mockClient = {
      live: {
        connect: async (params: LiveConnectParameters) => {
          connectConfigs.push(params);
          const idx = connectConfigs.length;
          callbacksList.push(params.callbacks);
          const session = {
            setupComplete: { sessionId: `s-${idx}` },
            sendRealtimeInput: () => {
              if (idx === 1) {
                sendCallsSession1++;
                throw new Error('WebSocket closed');
              }
              sendCallsSession2++;
            },
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            params.callbacks.onmessage({
              setupComplete: { sessionId: `s-${idx}` },
            } as unknown as LiveServerMessage);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const reconnectedSpy = vi.fn();
    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      reconnectBaseDelayMs: 0,
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onReconnected: reconnectedSpy,
        onError: () => {},
      },
    });

    const connectP = transcriber.connect();
    await vi.advanceTimersByTimeAsync(1);
    await connectP;

    expect(connectConfigs[0]?.config?.realtimeInputConfig).toBeUndefined();

    // 3 consecutive send errors must trigger automatic hotSwapSession recovery
    transcriber.sendPcmChunk('c1', 0.05);
    transcriber.sendPcmChunk('c2', 0.05);
    expect(connectConfigs).toHaveLength(1);

    transcriber.sendPcmChunk('c3', 0.05);
    await vi.advanceTimersByTimeAsync(10);

    expect(sendCallsSession1).toBe(3);
    expect(connectConfigs).toHaveLength(2);
    expect(reconnectedSpy).toHaveBeenCalledTimes(1);
    // Buffered failed chunks must be replayed on the recovered session
    expect(sendCallsSession2).toBeGreaterThanOrEqual(3);

    transcriber.close();
  });

  it('rejects connect() when WebSocket closes right after setupComplete before assignment', async () => {
    const mockClient = {
      live: {
        connect: async ({ callbacks }: LiveConnectParameters) => {
          const session = {
            sendRealtimeInput: () => {},
            close: () => {},
          } as unknown as Session;
          queueMicrotask(() => {
            callbacks.onmessage({
              setupComplete: { sessionId: 's-race' },
            } as unknown as LiveServerMessage);
            // Fire close synchronously after setupComplete before connect() assigns activeSession
            callbacks.onclose?.({ code: 1006, reason: 'early drop' } as CloseEvent);
          });
          return session;
        },
      },
    } as unknown as GoogleGenAI;

    const transcriber = new GeminiLiveTranscriber({
      apiKey: 'test-key',
      clientFactory: () => mockClient,
      callbacks: {
        onSetupReady: () => {},
        onInterimTranscript: () => {},
        onFinalSegment: () => {},
        onError: () => {},
      },
    });

    await expect(transcriber.connect()).rejects.toThrow('early drop');
    transcriber.close();
  });
});
