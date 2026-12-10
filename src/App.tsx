import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Clock, Mic, Play, Settings, Zap } from 'lucide-react';
import { BilingualTranscriptList } from './components/BilingualTranscriptList';
import { HistoryDrawer } from './components/HistoryDrawer';
import { RecorderDock } from './components/RecorderDock';
import { SettingsModal } from './components/SettingsModal';
import { SummaryAndChatPanel } from './components/SummaryAndChatPanel';
import {
  MobileAudioCapture,
  PreConnectRingBuffer,
  type PcmChunkEvent,
} from './services/audioCapture';
import {
  ParallelTranslationQueue,
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeWavFallbackFast,
  translateUtteranceFast,
} from './services/geminiTextService';
import { GeminiLiveTranscriber } from './services/liveTranscriber';
import {
  clearAllSessionRecords,
  deleteSessionRecord,
  listSessionRecords,
  loadAppSettings,
  saveAppSettings,
  saveSessionRecord,
} from './services/storage';
import {
  resolveBcp47LanguageCodes,
  type AppSettings,
  type ChatMessage,
  type InputLanguageMode,
  type LatencyMetrics,
  type RecorderPhase,
  type RecordingSessionRecord,
  type SummaryTemplate,
  type TranscriptSegment,
  type TranscriptViewMode,
} from './types/recording';
import {
  copyTextToClipboard,
  downloadMarkdownFile,
  shareOrCopyReport,
} from './utils/exportShare';
import { formatElapsedTimestamp } from './utils/pcmUtils';

function deriveSessionTitle(
  segments: TranscriptSegment[],
  summaryMarkdown: string,
  createdAt: number
): string {
  const summaryLines = summaryMarkdown
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'))
    .map((l) => l.replace(/^[-*•\s]+/, '').trim())
    .filter(Boolean);

  const candidate =
    summaryLines[0] ||
    segments[0]?.translatedText ||
    segments[0]?.verbatimText ||
    '';

  const clean = candidate.replace(/\*\*/g, '').trim().slice(0, 32);
  if (clean) return clean;

  const timeTag = new Date(createdAt).toLocaleTimeString('zh-TW', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  });
  return `語音筆記 ${timeTag}`;
}

export const App: React.FC = () => {
  const [settings, setSettings] = useState<AppSettings>(() => loadAppSettings());
  const [phase, setPhase] = useState<RecorderPhase>('IDLE');
  const [activeTab, setActiveTab] = useState<'transcript' | 'summary'>('transcript');
  const [viewMode, setViewMode] = useState<TranscriptViewMode>('bilingual');

  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [sessionCreatedAt, setSessionCreatedAt] = useState<number>(() => Date.now());
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [interimText, setInterimText] = useState<string>('');
  const [summaryTemplate, setSummaryTemplate] = useState<SummaryTemplate>(
    () => loadAppSettings().defaultTemplate
  );
  const [summaryMarkdown, setSummaryMarkdown] = useState<string>('');
  const [isSummarizing, setIsSummarizing] = useState<boolean>(false);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [isAskingQuestion, setIsAskingQuestion] = useState<boolean>(false);

  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [audioRms, setAudioRms] = useState<number>(0);
  const [isWakeLockActive, setIsWakeLockActive] = useState<boolean>(false);
  const [latencyMetrics, setLatencyMetrics] = useState<LatencyMetrics | undefined>(
    undefined
  );
  const [finalizingTickMs, setFinalizingTickMs] = useState<number>(0);

  const [statusNotice, setStatusNotice] = useState<string>('');
  const [errorBanner, setErrorBanner] = useState<string>('');
  const [toastMessage, setToastMessage] = useState<string>('');

  const [historyRecords, setHistoryRecords] = useState<RecordingSessionRecord[]>([]);
  const [isHistoryOpen, setIsHistoryOpen] = useState<boolean>(false);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [isDemoSession, setIsDemoSession] = useState<boolean>(false);

  // Mutable refs for real-time audio & streaming callbacks without stale closures
  const segmentsRef = useRef<TranscriptSegment[]>([]);
  const settingsRef = useRef<AppSettings>(settings);
  const audioCaptureRef = useRef<MobileAudioCapture | null>(null);
  const ringBufferRef = useRef<PreConnectRingBuffer<PcmChunkEvent>>(
    new PreConnectRingBuffer<PcmChunkEvent>(65)
  );
  const transcriberRef = useRef<GeminiLiveTranscriber | null>(null);
  const translationQueueRef = useRef<ParallelTranslationQueue>(
    new ParallelTranslationQueue(3)
  );
  const recordingStartAtRef = useRef<number>(0);
  const timerIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const demoTimersRef = useRef<Array<ReturnType<typeof setTimeout>>>([]);

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((prev) => (prev === msg ? '' : prev));
    }, 2200);
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const list = await listSessionRecords();
      setHistoryRecords(list);
    } catch {
      // Ignore IndexedDB unavailability in private restricted contexts
    }
  }, []);

  useEffect(() => {
    let active = true;
    listSessionRecords()
      .then((list) => {
        if (active) setHistoryRecords(list);
      })
      .catch(() => {
        // Ignore IndexedDB unavailability in restricted contexts
      });
    return () => {
      active = false;
    };
  }, []);

  const clearDemoTimers = useCallback(() => {
    for (const t of demoTimersRef.current) clearTimeout(t);
    demoTimersRef.current = [];
  }, []);

  useEffect(() => {
    return () => {
      clearDemoTimers();
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
      void audioCaptureRef.current?.stop();
      transcriberRef.current?.close();
    };
  }, [clearDemoTimers]);

  const persistCurrentRecord = useCallback(
    async (overrides?: Partial<RecordingSessionRecord>) => {
      const currentSegments = overrides?.segments ?? segmentsRef.current;
      const currentSummary = overrides?.summaryMarkdown ?? summaryMarkdown;
      if (currentSegments.length === 0 && !currentSummary) return;

      const createdAt = overrides?.createdAt ?? sessionCreatedAt;
      const record: RecordingSessionRecord = {
        id: overrides?.id ?? sessionId,
        title:
          overrides?.title ??
          deriveSessionTitle(currentSegments, currentSummary, createdAt),
        createdAt,
        durationMs: overrides?.durationMs ?? elapsedMs,
        inputLanguage: settingsRef.current.inputLanguage,
        targetLanguage: settingsRef.current.targetLanguage,
        summaryTemplate: overrides?.summaryTemplate ?? summaryTemplate,
        segments: currentSegments,
        summaryMarkdown: currentSummary,
        chatMessages: overrides?.chatMessages ?? chatMessages,
        latencyMetrics: overrides?.latencyMetrics ?? latencyMetrics,
      };

      await saveSessionRecord(record);
      await refreshHistory();
    },
    [
      chatMessages,
      elapsedMs,
      latencyMetrics,
      refreshHistory,
      sessionCreatedAt,
      sessionId,
      summaryMarkdown,
      summaryTemplate,
    ]
  );

  const enqueueSegmentTranslation = useCallback((seg: TranscriptSegment) => {
    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) return;

    const recentContext = segmentsRef.current
      .filter((s) => s.id !== seg.id)
      .slice(-3)
      .map((s) => s.verbatimText);

    translationQueueRef.current.enqueue(async () => {
      try {
        const translated = await translateUtteranceFast({
          apiKey,
          verbatimText: seg.verbatimText,
          inputLanguage: settingsRef.current.inputLanguage,
          targetLanguage: settingsRef.current.targetLanguage,
          recentContext,
        });
        segmentsRef.current = segmentsRef.current.map((item) =>
          item.id === seg.id
            ? { ...item, translatedText: translated, translationStatus: 'done' }
            : item
        );
        setSegments([...segmentsRef.current]);
      } catch {
        segmentsRef.current = segmentsRef.current.map((item) =>
          item.id === seg.id ? { ...item, translationStatus: 'error' } : item
        );
        setSegments([...segmentsRef.current]);
      }
    });
  }, []);

  const resetSessionWorkspace = useCallback(() => {
    clearDemoTimers();
    setIsDemoSession(false);
    const freshId = crypto.randomUUID();
    const now = Date.now();
    setSessionId(freshId);
    setSessionCreatedAt(now);
    segmentsRef.current = [];
    setSegments([]);
    setInterimText('');
    setSummaryMarkdown('');
    setChatMessages([]);
    setElapsedMs(0);
    setAudioRms(0);
    setLatencyMetrics(undefined);
    setErrorBanner('');
    setStatusNotice('');
    setSummaryTemplate(settingsRef.current.defaultTemplate);
    setActiveTab('transcript');
    setPhase('IDLE');
  }, [clearDemoTimers]);

  const handleStartRecording = useCallback(async () => {
    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) {
      setIsSettingsOpen(true);
      setErrorBanner('請先在設定中輸入你的 Gemini API Key 才能開始即時錄音。');
      return;
    }

    resetSessionWorkspace();
    setPhase('CONNECTING');
    setErrorBanner('');

    const startedAt = Date.now();
    recordingStartAtRef.current = startedAt;
    setSessionCreatedAt(startedAt);

    ringBufferRef.current.clear();
    const audioCapture = new MobileAudioCapture();
    audioCaptureRef.current = audioCapture;

    const customVocab = settingsRef.current.customVocabulary
      .split(/[,，\n]/)
      .map((s) => s.trim())
      .filter(Boolean);

    const languageCodes = resolveBcp47LanguageCodes(
      settingsRef.current.inputLanguage
    );

    const transcriber = new GeminiLiveTranscriber({
      apiKey,
      languageCodes,
      customVocabulary: customVocab,
      callbacks: {
        onSetupReady: () => {
          setPhase('RECORDING');
          ringBufferRef.current.attachConsumerAndFlush((chunk) => {
            transcriber.sendPcmChunk(chunk.base64Pcm);
          });
        },
        onInterimTranscript: (text) => {
          setInterimText(text);
        },
        onFinalSegment: (verbatimText, languageCode) => {
          const offsetMs = Math.max(0, Date.now() - recordingStartAtRef.current);
          const newSegment: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: offsetMs,
            formattedTime: formatElapsedTimestamp(offsetMs),
            verbatimText,
            translatedText: '',
            translationStatus: 'pending',
            detectedLanguage: languageCode,
          };
          segmentsRef.current = [...segmentsRef.current, newSegment];
          setSegments([...segmentsRef.current]);
          enqueueSegmentTranslation(newSegment);
        },
        onStatusNotice: (notice) => {
          setStatusNotice(notice);
        },
        onError: (err) => {
          setErrorBanner(err.message);
        },
      },
    });
    transcriberRef.current = transcriber;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      setElapsedMs(Date.now() - recordingStartAtRef.current);
    }, 200);

    try {
      // Launch mic capture (0ms ring-buffered) and WebSocket handshake concurrently!
      await Promise.all([
        audioCapture.start(
          (chunk) => {
            setAudioRms(chunk.rms);
            ringBufferRef.current.push(chunk);
          },
          (locked) => setIsWakeLockActive(locked)
        ),
        transcriber.connect(),
      ]);
    } catch (err) {
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      await audioCapture.stop();
      transcriber.close();
      ringBufferRef.current.clear();
      setAudioRms(0);
      setPhase('IDLE');
      setErrorBanner(
        err instanceof Error ? err.message : '啟動麥克風或 Gemini 連線失敗。'
      );
    }
  }, [enqueueSegmentTranslation, resetSessionWorkspace]);

  const handleStopRecording = useCallback(async () => {
    if (isDemoSession) {
      clearDemoTimers();
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      setInterimText('');
      setAudioRms(0);
      setPhase('FINALIZING');
      setActiveTab('summary');
      setIsSummarizing(true);
      const demoSummary = `### 💡 主要重點
- 行動端錄音架構採用 **Gemini 3.5 Transcribe Live** 即時串流，停止後 **2 秒內**完成全套輸出。
- 透過「邊錄邊逐句翻譯」機制，解決長演講或課堂錄音結束後等待全文翻譯的時間瓶頸。

### 📌 關鍵觀點與知識脈絡
- **[00:01]** 傳統錄完才整檔上傳超過 2 分鐘就會突破 5 秒上限，改用 100ms PCM WebSocket 串流徹底消除上傳等待。
- **[00:03]** 每句定稿當下即由 **Gemini 3.5 Flash-Lite** 背景同步整理為繁體中文，兼顧原音忠實度與閱讀流暢度。

### 🔍 重要專有名詞與數據
- **16kHz 16-bit PCM**：Gemini Live API 最佳低延遲串流音訊規格。
- **< 5 秒目標**：停止錄音後完成最後一句收尾與全文重點條列的時間上限。`;
      setTimeout(async () => {
        setSummaryMarkdown(demoSummary);
        setIsSummarizing(false);
        const metrics: LatencyMetrics = {
          stopToTranscriptMs: 180,
          stopToCompleteMs: 1120,
        };
        setLatencyMetrics(metrics);
        setPhase('COMPLETED');
        await persistCurrentRecord({
          summaryMarkdown: demoSummary,
          latencyMetrics: metrics,
        });
      }, 650);
      return;
    }

    const tStop = performance.now();
    const finalDurationMs = Math.max(0, Date.now() - recordingStartAtRef.current);
    setElapsedMs(finalDurationMs);

    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    setPhase('FINALIZING');
    setAudioRms(0);
    setIsSummarizing(true);
    setActiveTab('summary');

    const stopwatchTimer = setInterval(() => {
      setFinalizingTickMs(Math.round(performance.now() - tStop));
    }, 80);

    try {
      const activeCapture = audioCaptureRef.current;
      const fallbackWavBase64 = activeCapture?.exportFallbackWavBase64() ?? null;
      await activeCapture?.stop();
      activeCapture?.clearFallbackBuffer();
      audioCaptureRef.current = null;
      ringBufferRef.current.clear();

      if (transcriberRef.current) {
        await transcriberRef.current.stopAndFlush();
        transcriberRef.current = null;
      }

      const apiKey = settingsRef.current.apiKey.trim();

      // Safety net: if Live stream produced 0 segments on an ultra-short clip despite audible voice,
      // transcribe directly from the in-memory WAV buffer in ~1s so no speech is ever lost!
      if (segmentsRef.current.length === 0 && fallbackWavBase64 && apiKey) {
        const recoveredText = await transcribeWavFallbackFast({
          apiKey,
          wavBase64: fallbackWavBase64,
          inputLanguage: settingsRef.current.inputLanguage,
          customVocabulary: settingsRef.current.customVocabulary,
        });
        if (recoveredText) {
          const recoveredSeg: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: 0,
            formattedTime: '00:00',
            verbatimText: recoveredText,
            translatedText: '',
            translationStatus: 'pending',
          };
          segmentsRef.current = [recoveredSeg];
          setSegments([recoveredSeg]);
          enqueueSegmentTranslation(recoveredSeg);
        }
      }

      const stopToTranscriptMs = Math.round(performance.now() - tStop);
      const currentTemplate = summaryTemplate;

      let finalSummary = '';
      await Promise.all([
        translationQueueRef.current.waitForIdle(2400),
        streamStructuredSummary({
          apiKey,
          segments: segmentsRef.current,
          template: currentTemplate,
          onChunk: (partial) => {
            setSummaryMarkdown(partial);
          },
        }).then((full) => {
          finalSummary = full;
        }),
      ]);

      const stopToCompleteMs = Math.round(performance.now() - tStop);
      const metrics: LatencyMetrics = {
        stopToTranscriptMs,
        stopToCompleteMs,
      };

      setSummaryMarkdown(finalSummary);
      setLatencyMetrics(metrics);
      setPhase('COMPLETED');

      await persistCurrentRecord({
        durationMs: finalDurationMs,
        segments: [...segmentsRef.current],
        summaryMarkdown: finalSummary,
        latencyMetrics: metrics,
      });
    } catch (err) {
      setPhase('COMPLETED');
      setErrorBanner(
        err instanceof Error ? err.message : '產出總結時發生錯誤，請檢查網路或 API Key。'
      );
    } finally {
      clearInterval(stopwatchTimer);
      setIsSummarizing(false);
    }
  }, [
    clearDemoTimers,
    enqueueSegmentTranslation,
    isDemoSession,
    persistCurrentRecord,
    summaryTemplate,
  ]);

  const handleRunInteractiveDemo = useCallback(() => {
    resetSessionWorkspace();
    setIsDemoSession(true);
    setPhase('RECORDING');
    const startedAt = Date.now();
    recordingStartAtRef.current = startedAt;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      setElapsedMs(Date.now() - recordingStartAtRef.current);
      setAudioRms(0.28 + Math.random() * 0.55);
    }, 150);

    const t1 = setTimeout(() => {
      setInterimText('Okay team, let us review the mobile latency target...');
    }, 300);

    const t2 = setTimeout(() => {
      setInterimText('');
      const seg1: TranscriptSegment = {
        id: crypto.randomUUID(),
        timestampMs: 1400,
        formattedTime: '00:01',
        verbatimText:
          'Okay team, um, let us review the mobile voice latency target—everything must finish within 5 seconds after pressing Stop.',
        translatedText: '',
        translationStatus: 'pending',
        detectedLanguage: 'en-US',
      };
      segmentsRef.current = [seg1];
      setSegments([seg1]);

      const t2b = setTimeout(() => {
        segmentsRef.current = segmentsRef.current.map((s) =>
          s.id === seg1.id
            ? {
                ...s,
                translatedText:
                  '各位團隊成員，我們來確認行動端語音的延遲目標——按下停止後，所有結果都必須在 5 秒內輸出完成。',
                translationStatus: 'done',
              }
            : s
        );
        setSegments([...segmentsRef.current]);
      }, 420);
      demoTimersRef.current.push(t2b);
    }, 1350);

    const t3 = setTimeout(() => {
      setInterimText('所以我們用 Gemini 3.5 Transcribe Live 邊錄邊轉，再搭配...');
    }, 2100);

    const t4 = setTimeout(() => {
      setInterimText('');
      const seg2: TranscriptSegment = {
        id: crypto.randomUUID(),
        timestampMs: 3200,
        formattedTime: '00:03',
        verbatimText:
          '所以我們那個直接用 Gemini 3.5 Transcribe Live 邊錄邊串流，再搭配 Flash-Lite 逐句背景翻成繁體中文。',
        translatedText:
          '因此我們直接採用 Gemini 3.5 Transcribe Live 邊錄邊串流，並搭配 Flash-Lite 在背景逐句同步整理為繁體中文。',
        translationStatus: 'done',
        detectedLanguage: 'cmn-Hant-TW',
      };
      segmentsRef.current = [...segmentsRef.current, seg2];
      setSegments([...segmentsRef.current]);
    }, 3200);

    demoTimersRef.current.push(t1, t2, t3, t4);
  }, [resetSessionWorkspace]);

  const handleRetryTranslation = useCallback(
    (segmentId: string) => {
      const target = segmentsRef.current.find((s) => s.id === segmentId);
      if (!target) return;
      segmentsRef.current = segmentsRef.current.map((s) =>
        s.id === segmentId ? { ...s, translationStatus: 'pending' } : s
      );
      setSegments([...segmentsRef.current]);
      enqueueSegmentTranslation(target);
    },
    [enqueueSegmentTranslation]
  );

  const handleChangeTemplate = useCallback(
    async (nextTemplate: SummaryTemplate) => {
      setSummaryTemplate(nextTemplate);
      if (segmentsRef.current.length === 0 || phase !== 'COMPLETED') return;

      if (isDemoSession && !settingsRef.current.apiKey.trim()) {
        showToast(`已切換至「${nextTemplate === 'meeting' ? '會議' : nextTemplate === 'lecture' ? '演講' : '靈感'}」模板`);
        return;
      }

      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) {
        setIsSettingsOpen(true);
        return;
      }

      setIsSummarizing(true);
      setSummaryMarkdown('');
      try {
        const nextSummary = await streamStructuredSummary({
          apiKey,
          segments: segmentsRef.current,
          template: nextTemplate,
          onChunk: (partial) => setSummaryMarkdown(partial),
        });
        setSummaryMarkdown(nextSummary);
        await persistCurrentRecord({
          summaryTemplate: nextTemplate,
          summaryMarkdown: nextSummary,
        });
      } catch (err) {
        setErrorBanner(
          err instanceof Error ? err.message : '重新產出模板總結失敗。'
        );
      } finally {
        setIsSummarizing(false);
      }
    },
    [isDemoSession, persistCurrentRecord, phase, showToast]
  );

  const handleAskQuestion = useCallback(
    async (question: string) => {
      const userMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'user',
        content: question,
        createdAt: Date.now(),
      };
      const assistantId = crypto.randomUUID();
      const placeholderMsg: ChatMessage = {
        id: assistantId,
        role: 'assistant',
        content: '',
        createdAt: Date.now(),
      };

      const updatedHistory = [...chatMessages, userMsg, placeholderMsg];
      setChatMessages(updatedHistory);
      setIsAskingQuestion(true);

      if (isDemoSession && !settingsRef.current.apiKey.trim()) {
        setTimeout(async () => {
          const demoReply =
            '根據錄音 **[00:01]** 與 **[00:03]**，目標延遲為**按下停止後 5 秒內**完成所有輸出；架構上透過 **Gemini 3.5 Transcribe Live** 即時串流加上 **Flash-Lite** 背景逐句翻譯達成。';
          const finalChat = [...chatMessages, userMsg, { ...placeholderMsg, content: demoReply }];
          setChatMessages(finalChat);
          setIsAskingQuestion(false);
          await persistCurrentRecord({ chatMessages: finalChat });
        }, 480);
        return;
      }

      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) {
        setIsAskingQuestion(false);
        setIsSettingsOpen(true);
        return;
      }

      try {
        const answer = await streamFollowUpAnswer({
          apiKey,
          segments: segmentsRef.current,
          summaryMarkdown,
          chatHistory: chatMessages,
          question,
          onChunk: (partial) => {
            setChatMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: partial } : m))
            );
          },
        });

        const finalChat = [
          ...chatMessages,
          userMsg,
          { ...placeholderMsg, content: answer },
        ];
        setChatMessages(finalChat);
        await persistCurrentRecord({ chatMessages: finalChat });
      } catch (err) {
        const errText =
          err instanceof Error ? `追問失敗：${err.message}` : '追問失敗，請稍後再試。';
        setChatMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, content: errText } : m))
        );
      } finally {
        setIsAskingQuestion(false);
      }
    },
    [chatMessages, isDemoSession, persistCurrentRecord, summaryMarkdown]
  );

  const buildActiveRecordObject = useCallback((): RecordingSessionRecord => {
    return {
      id: sessionId,
      title: deriveSessionTitle(segmentsRef.current, summaryMarkdown, sessionCreatedAt),
      createdAt: sessionCreatedAt,
      durationMs: elapsedMs,
      targetLanguage: settings.targetLanguage,
      summaryTemplate,
      segments: segmentsRef.current,
      summaryMarkdown,
      chatMessages,
      latencyMetrics,
    };
  }, [
    chatMessages,
    elapsedMs,
    latencyMetrics,
    sessionCreatedAt,
    sessionId,
    settings.targetLanguage,
    summaryMarkdown,
    summaryTemplate,
  ]);

  const handleSelectHistoryRecord = useCallback((rec: RecordingSessionRecord) => {
    setIsDemoSession(false);
    setSessionId(rec.id);
    setSessionCreatedAt(rec.createdAt);
    segmentsRef.current = rec.segments;
    setSegments(rec.segments);
    setInterimText('');
    setSummaryTemplate(rec.summaryTemplate);
    setSummaryMarkdown(rec.summaryMarkdown);
    setChatMessages(rec.chatMessages);
    setElapsedMs(rec.durationMs);
    setLatencyMetrics(rec.latencyMetrics);
    setErrorBanner('');
    setPhase('COMPLETED');
    setActiveTab(rec.summaryMarkdown ? 'summary' : 'transcript');
  }, []);

  const hasContent = segments.length > 0 || Boolean(summaryMarkdown);
  const isRecordingActive = phase === 'CONNECTING' || phase === 'RECORDING';

  return (
    <div className="app-shell">
      {toastMessage && (
        <div className="toast-floater" role="status">
          {toastMessage}
        </div>
      )}

      <header className="top-bar">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            <span className={`brand-dot ${isRecordingActive ? 'is-recording' : ''}`} />
          </div>
          <h1 className="brand-title">FlashNote AI</h1>
        </div>

        <div className="top-actions">
          <button
            id="btn-open-history"
            type="button"
            className="icon-btn"
            disabled={isRecordingActive}
            onClick={() => setIsHistoryOpen(true)}
          >
            <Clock size={15} />
            <span>紀錄 ({historyRecords.length})</span>
          </button>

          <button
            id="btn-open-settings"
            type="button"
            className="icon-btn has-badge"
            disabled={isRecordingActive}
            onClick={() => setIsSettingsOpen(true)}
            aria-label="開啟設定"
          >
            <Settings size={15} />
            {!settings.apiKey.trim() && <span className="key-missing-dot" />}
          </button>
        </div>
      </header>

      {(hasContent || isRecordingActive || phase === 'FINALIZING') && (
        <nav className="workspace-nav" aria-label="內容檢視切換">
          <div className="segmented-tabs" role="tablist">
            <button
              id="tab-transcript"
              type="button"
              role="tab"
              aria-selected={activeTab === 'transcript'}
              className={`tab-btn ${activeTab === 'transcript' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('transcript')}
            >
              雙語逐字稿
              {segments.length > 0 && (
                <span className="tab-count">{segments.length}</span>
              )}
            </button>

            <button
              id="tab-summary"
              type="button"
              role="tab"
              aria-selected={activeTab === 'summary'}
              className={`tab-btn ${activeTab === 'summary' ? 'is-active' : ''}`}
              onClick={() => setActiveTab('summary')}
            >
              總結與追問
            </button>
          </div>

          {phase === 'FINALIZING' && (
            <span className="telemetry-chip is-working">
              <Zap size={12} />
              {(finalizingTickMs / 1000).toFixed(1)}s 收尾中
            </span>
          )}

          {phase === 'COMPLETED' && latencyMetrics?.stopToCompleteMs !== undefined && (
            <span
              className="telemetry-chip is-fast"
              title={`逐字稿定稿 ${(
                (latencyMetrics.stopToTranscriptMs ?? 0) / 1000
              ).toFixed(2)}s / 總結與翻譯全部完成 ${(
                latencyMetrics.stopToCompleteMs / 1000
              ).toFixed(2)}s`}
            >
              <Zap size={12} />
              {(latencyMetrics.stopToCompleteMs / 1000).toFixed(2)}s 完成
            </span>
          )}

          {isRecordingActive && (
            <span className="telemetry-chip is-live">
              {statusNotice || (phase === 'CONNECTING' ? '連線握手中' : 'LIVE 串流中')}
            </span>
          )}
        </nav>
      )}

      {!settings.apiKey.trim() && phase === 'IDLE' && !hasContent && (
        <div className="alert-bar">
          <span>首次使用請先填入 Gemini API Key（僅保存在你的手機本機）。</span>
          <button
            id="btn-banner-setup-key"
            type="button"
            className="alert-action-btn"
            onClick={() => setIsSettingsOpen(true)}
          >
            設定金鑰
          </button>
        </div>
      )}

      {errorBanner && (
        <div className="alert-bar is-error" role="alert">
          <span>{errorBanner}</span>
          <button
            type="button"
            className="alert-action-btn"
            onClick={() => setErrorBanner('')}
          >
            關閉
          </button>
        </div>
      )}

      <main className="workspace-body">
        {phase === 'IDLE' && !hasContent ? (
          <div className="empty-stage">
            <div className="empty-icon-ring">
              <Mic size={26} />
            </div>
            <h2 className="empty-headline">邊錄邊轉・停止 5 秒內極速總結</h2>
            <p className="empty-desc">
              直連 Gemini 3.5 Transcribe Live 與 Flash-Lite，說話同時產出原音逐字稿與繁體中文翻譯；按下停止即由 Gemini 4 Hydrogen 串流重點摘要與追問。
            </p>
            <div className="spec-row">
              <span className="spec-tag">16kHz PCM 直連串流</span>
              <span className="spec-tag">同步繁體中文對照</span>
              <span className="spec-tag">純文字本機省空間</span>
            </div>
            <button
              id="btn-run-demo"
              type="button"
              className="secondary-pill-btn"
              onClick={handleRunInteractiveDemo}
            >
              <Play size={13} fill="currentColor" />
              免麥克風・3 秒預覽極速串流體驗
            </button>
          </div>
        ) : activeTab === 'transcript' ? (
          <BilingualTranscriptList
            segments={segments}
            interimText={interimText}
            phase={phase}
            targetLanguage={settings.targetLanguage}
            viewMode={viewMode}
            onChangeViewMode={setViewMode}
            onRetryTranslation={handleRetryTranslation}
            onCopyTranscript={async () => {
              const text = segments
                .map(
                  (s) =>
                    `[${s.formattedTime}] ${s.verbatimText}${
                      s.translatedText ? `\n${s.translatedText}` : ''
                    }`
                )
                .join('\n\n');
              await copyTextToClipboard(text);
              showToast('已複製雙語逐字稿');
            }}
          />
        ) : (
          <SummaryAndChatPanel
            summaryMarkdown={summaryMarkdown}
            isSummarizing={isSummarizing}
            template={summaryTemplate}
            onChangeTemplate={handleChangeTemplate}
            onCopySummary={async () => {
              await copyTextToClipboard(summaryMarkdown);
              showToast('已複製重點總結');
            }}
            chatMessages={chatMessages}
            isAskingQuestion={isAskingQuestion}
            onAskQuestion={handleAskQuestion}
          />
        )}
      </main>

      <RecorderDock
        phase={phase}
        elapsedMs={elapsedMs}
        audioRms={audioRms}
        isWakeLockActive={isWakeLockActive}
        hasContent={hasContent}
        inputLanguage={settings.inputLanguage}
        onChangeInputLanguage={(nextMode: InputLanguageMode) => {
          const updated: AppSettings = { ...settings, inputLanguage: nextMode };
          setSettings(updated);
          saveAppSettings(updated);
        }}
        onStartRecording={handleStartRecording}
        onStopRecording={handleStopRecording}
        onNewSession={resetSessionWorkspace}
        onShareReport={async () => {
          const outcome = await shareOrCopyReport(buildActiveRecordObject());
          if (outcome === 'copied') {
            showToast('已複製完整 Markdown 報告至剪貼簿');
          }
        }}
        onDownloadMarkdown={() => {
          downloadMarkdownFile(buildActiveRecordObject());
          showToast('已下載 Markdown 紀錄檔');
        }}
      />

      {isSettingsOpen && (
        <SettingsModal
          isOpen={isSettingsOpen}
          settings={settings}
          onSave={(next) => {
            setSettings(next);
            saveAppSettings(next);
            if (phase === 'IDLE' && !hasContent) {
              setSummaryTemplate(next.defaultTemplate);
            }
            setErrorBanner('');
            showToast('設定已儲存於本機');
          }}
          onClose={() => setIsSettingsOpen(false)}
        />
      )}

      <HistoryDrawer
        isOpen={isHistoryOpen}
        records={historyRecords}
        activeRecordId={hasContent ? sessionId : null}
        onClose={() => setIsHistoryOpen(false)}
        onSelectRecord={handleSelectHistoryRecord}
        onDeleteRecord={async (id) => {
          await deleteSessionRecord(id);
          await refreshHistory();
          if (id === sessionId && hasContent) {
            resetSessionWorkspace();
          }
        }}
        onClearAll={async () => {
          await clearAllSessionRecords();
          await refreshHistory();
          resetSessionWorkspace();
          showToast('已清空本機歷史紀錄');
        }}
      />
    </div>
  );
};

export default App;
