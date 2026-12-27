import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RecorderDock } from '../components/RecorderDock';
import {
  normalizeAudioRmsForMeter,
  shouldRenderAudioRmsChange,
} from '../utils/pcmUtils';

function renderDock(overrides: Partial<React.ComponentProps<typeof RecorderDock>>) {
  const noop = () => {};
  return renderToStaticMarkup(
    React.createElement(RecorderDock, {
      phase: 'RECORDING',
      elapsedMs: 4000,
      audioRms: 0,
      isWakeLockActive: true,
      hasContent: false,
      inputLanguage: 'fr-FR',
      transcriptionMode: 'live',
      vadEnabled: false,
      isVadSpeaking: false,
      vadSavedPercent: 0,
      onChangeInputLanguage: noop,
      onChangeTranscriptionMode: noop,
      onToggleVadEnabled: noop,
      onStartRecording: noop,
      onCancelConnecting: noop,
      onStopRecording: noop,
      onNewSession: noop,
      onShareReport: noop,
      onDownloadMarkdown: noop,
      ...overrides,
    })
  );
}

function parseWaveBars(html: string) {
  const matches = [...html.matchAll(/<span class="([^"]*wave-bar[^"]*)" style="height:(\d+)px"><\/span>/g)];
  return matches.map((m) => ({
    className: m[1],
    heightPx: Number(m[2]),
    isHot: m[1].split(/\s+/).includes('is-hot'),
    isEco: m[1].split(/\s+/).includes('is-eco'),
  }));
}

describe('Perceptual dB audio meter helpers', () => {
  it('maps silence, invalid inputs, soft speech, mobile speech, and loud speech accurately', () => {
    expect(normalizeAudioRmsForMeter(0)).toBe(0);
    expect(normalizeAudioRmsForMeter(-1)).toBe(0);
    expect(normalizeAudioRmsForMeter(Number.NaN)).toBe(0);
    expect(normalizeAudioRmsForMeter(Number.POSITIVE_INFINITY)).toBe(0);
    expect(normalizeAudioRmsForMeter(0.012)).toBe(0);

    const soft = normalizeAudioRmsForMeter(0.025);
    const mobileSpeech = normalizeAudioRmsForMeter(0.08);
    const clearSpeech = normalizeAudioRmsForMeter(0.15);
    const loud = normalizeAudioRmsForMeter(0.65);

    expect(soft).toBeGreaterThan(0.15);
    expect(soft).toBeLessThan(mobileSpeech);
    expect(mobileSpeech).toBeGreaterThan(0.4);
    expect(mobileSpeech).toBeLessThan(clearSpeech);
    expect(clearSpeech).toBeGreaterThan(0.55);
    expect(clearSpeech).toBeLessThan(loud);
    expect(loud).toBe(1);
    expect(normalizeAudioRmsForMeter(1.0)).toBe(1);
  });

  it('throttles silence/micro-jitter while keeping soft speech dynamic and guaranteeing silence decay', () => {
    // Silence stays suppressed
    expect(shouldRenderAudioRmsChange(0, 0.008)).toBe(false);
    // Soft speech onset triggers immediately
    expect(shouldRenderAudioRmsChange(0, 0.025)).toBe(true);
    // Soft speech dynamics are preserved (would have been swallowed by 0.018 linear deadband)
    expect(shouldRenderAudioRmsChange(0.03, 0.045)).toBe(true);
    // Tiny jitter at loud level is suppressed
    expect(shouldRenderAudioRmsChange(0.3, 0.305)).toBe(false);
    // Dropping back to silence always triggers a render so bars never stick non-zero
    expect(shouldRenderAudioRmsChange(0.024, 0.005)).toBe(true);
  });
});

describe('RecorderDock waveform meter rendering', () => {
  it('renders 18 flat grey bars at quiet room floor', () => {
    const html = renderDock({
      phase: 'RECORDING',
      transcriptionMode: 'live',
      vadEnabled: false,
      audioRms: 0.008,
    });
    const bars = parseWaveBars(html);
    expect(bars).toHaveLength(18);
    expect(bars.filter((b) => b.isHot)).toHaveLength(0);
    expect(bars.every((b) => b.heightPx === 7)).toBe(true);
  });

  it('activates multiple orange is-hot bars with height > 7px for unboosted mobile speech (0.04 and 0.08)', () => {
    for (const rms of [0.04, 0.08]) {
      const html = renderDock({
        phase: 'RECORDING',
        transcriptionMode: 'live',
        vadEnabled: false,
        audioRms: rms,
      });
      const bars = parseWaveBars(html);
      expect(bars).toHaveLength(18);
      expect(bars.filter((b) => b.isHot).length).toBeGreaterThan(1);
      expect(bars.filter((b) => b.isEco)).toHaveLength(0);
      expect(bars.some((b) => b.heightPx > 7)).toBe(true);
    }
  });

  it('respects VAD speaking gate for is-hot while still animating bar heights', () => {
    const speakingHtml = renderDock({
      phase: 'RECORDING',
      transcriptionMode: 'live',
      vadEnabled: true,
      isVadSpeaking: true,
      audioRms: 0.08,
    });
    const speakingBars = parseWaveBars(speakingHtml);
    expect(speakingBars).toHaveLength(18);
    expect(speakingBars.filter((b) => b.isHot).length).toBeGreaterThan(1);
    expect(speakingBars.some((b) => b.heightPx > 7)).toBe(true);

    const silentGateHtml = renderDock({
      phase: 'RECORDING',
      transcriptionMode: 'live',
      vadEnabled: true,
      isVadSpeaking: false,
      audioRms: 0.08,
    });
    const silentGateBars = parseWaveBars(silentGateHtml);
    expect(silentGateBars).toHaveLength(18);
    expect(silentGateBars.filter((b) => b.isHot)).toHaveLength(0);
    expect(silentGateBars.some((b) => b.heightPx > 7)).toBe(true);
  });

  it('renders eco green class (is-hot is-eco) in eco mode while speaking', () => {
    const html = renderDock({
      phase: 'RECORDING',
      transcriptionMode: 'eco',
      vadEnabled: true,
      isVadSpeaking: true,
      audioRms: 0.08,
    });
    const bars = parseWaveBars(html);
    expect(bars).toHaveLength(18);
    const ecoHotBars = bars.filter((b) => b.isHot && b.isEco);
    expect(ecoHotBars.length).toBeGreaterThan(1);
    expect(html).toContain('is-hot is-eco');
  });
});
