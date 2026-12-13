import { describe, expect, it } from 'vitest';
import type { GoogleGenAI } from '@google/genai';
import {
  BATCH_TRANSCRIBE_MODEL,
  extractAudioTranscriptionText,
  transcribeWavFallbackFast,
} from '../services/geminiTextService';
import { LIVE_TRANSCRIBE_MODEL } from '../services/liveTranscriber';
import { DEFAULT_MODEL_PRICING } from '../services/usageMonitor';

function fakeClient(response: unknown, calls: any[]): () => GoogleGenAI {
  return () =>
    ({
      models: {
        generateContent: async (req: unknown) => {
          calls.push(req);
          return response;
        },
      },
    }) as unknown as GoogleGenAI;
}

describe('Gemini Transcribe 1 upgrade', () => {
  it('uses the new model ids and pricing', () => {
    expect(LIVE_TRANSCRIBE_MODEL).toBe('gemini-transcribe-live-1');
    expect(BATCH_TRANSCRIBE_MODEL).toBe('gemini-transcribe-1');
    expect(DEFAULT_MODEL_PRICING['gemini-transcribe-live-1'].inputPerMillionUsd).toBe(2.5);
    expect(DEFAULT_MODEL_PRICING['gemini-transcribe-1'].outputPerMillionUsd).toBe(7.5);
    expect(DEFAULT_MODEL_PRICING['gemini-3.5-transcribe-live'].inputPerMillionUsd).toBe(3.5);
  });

  it('extracts and joins transcription parts without duplicates', () => {
    expect(
      extractAudioTranscriptionText({
        candidates: [
          {
            content: {
              parts: [
                { audioTranscription: { text: 'Hello' }, text: 'Hello' },
                { text: '', audio_transcription: { text: 'world' } },
              ],
            },
          },
        ],
      })
    ).toBe('Hello world');
    expect(extractAudioTranscriptionText({ text: '  fallback ' })).toBe('fallback');
  });

  it('sends audio-only request with VERBATIM config and no thinkingConfig', async () => {
    const calls: any[] = [];
    const usage: any[] = [];
    const vocab = Array.from({ length: 1050 }, (_, i) => `t${i}`).join(',');
    const text = await transcribeWavFallbackFast({
      apiKey: 'k',
      wavBase64: 'AAAA',
      inputLanguage: 'en-de' as any,
      customVocabulary: vocab,
      clientFactory: fakeClient(
        { text: 'ok', usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 2 } },
        calls
      ),
      onUsage: (d) => usage.push(d),
    });
    expect(text).toBe('ok');
    const req = calls[0];
    expect(req.model).toBe('gemini-transcribe-1');
    expect(req.contents).toEqual([{ inlineData: { mimeType: 'audio/wav', data: 'AAAA' } }]);
    expect(req.config.thinkingConfig).toBeUndefined();
    expect(req.config.audioTranscriptionConfig.languageCodes).toEqual(['en-US', 'de-DE']);
    expect(req.config.audioTranscriptionConfig.customVocabulary).toHaveLength(1000);
    expect(usage[0]?.model).toBe('gemini-transcribe-1');
  });

  it('omits languageCodes for auto', async () => {
    const calls: any[] = [];
    await transcribeWavFallbackFast({
      apiKey: 'k',
      wavBase64: 'AAAA',
      inputLanguage: 'auto' as any,
      clientFactory: fakeClient({ text: '' }, calls),
    });
    expect(calls[0].config.audioTranscriptionConfig.languageCodes).toBeUndefined();
  });
});
