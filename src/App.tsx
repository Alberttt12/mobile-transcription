import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Clock, Coins, Leaf, Mic, Play, Settings, ShieldCheck, Zap } from 'lucide-react';
import { BilingualTranscriptList } from './components/BilingualTranscriptList';
import { HistoryDrawer } from './components/HistoryDrawer';
import { RecorderDock } from './components/RecorderDock';
import { SettingsModal } from './components/SettingsModal';
import { SummaryAndChatPanel } from './components/SummaryAndChatPanel';
import { UsageMonitorModal } from './components/UsageMonitorModal';
import {
  MobileAudioCapture,
  PreConnectRingBuffer,
  type PcmChunkEvent,
} from './services/audioCapture';
import {
  formatTranslationErrorHint,
  ParallelTranslationQueue,
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  transcribeWavFallbackFast,
  translateUtteranceFast,
  trimBoundaryOverlap,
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
import { formatUsd, usageMonitor } from './services/usageMonitor';
import { EcoVadSegmenter, LiveVadStreamGate } from './services/vadEngine';
import {
  resolveBcp47LanguageCodes,
  type AppSettings,
  type ChatMessage,
  type InputLanguageMode,
  type LatencyMetrics,
  type RecorderPhase,
  type RecordingSessionRecord,
  type TranscriptionMode,
  type TranscriptSegment,
  type TranscriptViewMode,
} from './types/recording';
import type { UsageSnapshot } from './types/usage';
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
  const [sessionMode, setSessionMode] = useState<TranscriptionMode>(
    () => loadAppSettings().transcriptionMode
  );
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [interimText, setInterimText] = useState<string>('');
  const [summaryMarkdown, setSummaryMarkdown] = useState<string>('');
  const [isSummarizing, setIsSummarizing] = useState<boolean>(false);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [isAskingQuestion, setIsAskingQuestion] = useState<boolean>(false);

  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [audioRms, setAudioRms] = useState<number>(0);
  const [isWakeLockActive, setIsWakeLockActive] = useState<boolean>(false);
  const [isVadSpeaking, setIsVadSpeaking] = useState<boolean>(false);
  const [vadSavedPercent, setVadSavedPercent] = useState<number>(0);
  const [pendingEcoUtterances, setPendingEcoUtterances] = useState<number>(0);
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
  const [isUsageMonitorOpen, setIsUsageMonitorOpen] = useState<boolean>(false);
  const [usageSnapshot, setUsageSnapshot] = useState<UsageSnapshot>(() =>
    usageMonitor.getSnapshot()
  );
  const [isDemoSession, setIsDemoSession] = useState<boolean>(false);

  // Mutable refs for real-time audio & streaming callbacks without stale closures
  const segmentsRef = useRef<TranscriptSegment[]>([]);
  const settingsRef = useRef<AppSettings>(settings);
  const audioCaptureRef = useRef<MobileAudioCapture | null>(null);
  const ringBufferRef = useRef<PreConnectRingBuffer<PcmChunkEvent>>(
    new PreConnectRingBuffer<PcmChunkEvent>(65)
  );
  const transcriberRef = useRef<GeminiLiveTranscriber | null>(null);
  const liveVadGateRef = useRef<LiveVadStreamGate | null>(null);
  const ecoSegmenterRef = useRef<EcoVadSegmenter | null>(null);
  const recordingModeRef = useRef<TranscriptionMode>(settings.transcriptionMode);
  const sessionGenerationRef = useRef<number>(0);
  const ecoSeqRef = useRef<number>(0);
  const ecoMetaMapRef = useRef<
    Map<string, { seq: number; hasOverlapWithPrevious: boolean }>
  >(new Map());
  const translationQueueRef = useRef<ParallelTranslationQueue>(
    new ParallelTranslationQueue(3)
  );
  const ecoQueueRef = useRef<ParallelTranslationQueue>(
    new ParallelTranslationQueue(3)
  );
  const recordingStartAtRef = useRef<number>(0);
  const timerIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const demoTimersRef = useRef<Array<ReturnType<typeof setTimeout>>>([]);
  const phaseRef = useRef<RecorderPhase>(phase);
  const isDemoSessionRef = useRef<boolean>(isDemoSession);
  const persistCurrentRecordRef = useRef<
    (overrides?: Partial<RecordingSessionRecord>) => Promise<void>
  >(async () => {});

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  useEffect(() => {
    isDemoSessionRef.current = isDemoSession;
  }, [isDemoSession]);

  useEffect(() => {
    const syncSnapshot = () => {
      setUsageSnapshot(usageMonitor.getSnapshot());
    };
    const unsubscribe = usageMonitor.subscribe(syncSnapshot);
    const handleVisibility = () => {
      if (document.visibilityState === 'visible') {
        usageMonitor.refreshDateBoundary();
      }
    };
    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      unsubscribe();
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, []);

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
        transcriptionMode: overrides?.transcriptionMode ?? sessionMode,
        targetLanguage: settingsRef.current.targetLanguage,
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
      sessionMode,
      summaryMarkdown,
    ]
  );

  useEffect(() => {
    persistCurrentRecordRef.current = persistCurrentRecord;
  }, [persistCurrentRecord]);

  const enqueueSegmentTranslation = useCallback((seg: TranscriptSegment) => {
    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) return;
    const gen = sessionGenerationRef.current;

    const segIdx = segmentsRef.current.findIndex((s) => s.id === seg.id);
    const precedingSegments =
      segIdx >= 0
        ? segmentsRef.current.slice(Math.max(0, segIdx - 3), segIdx)
        : segmentsRef.current.filter((s) => s.id !== seg.id).slice(-3);
    const recentContext = precedingSegments.map((s) => s.verbatimText);

    translationQueueRef.current.enqueue(async () => {
      try {
        const translated = await translateUtteranceFast({
          apiKey,
          verbatimText: seg.verbatimText,
          inputLanguage: settingsRef.current.inputLanguage,
          targetLanguage: settingsRef.current.targetLanguage,
          customVocabulary: settingsRef.current.customVocabulary,
          recentContext,
        });
        if (sessionGenerationRef.current !== gen) return;
        segmentsRef.current = segmentsRef.current.map((item) =>
          item.id === seg.id
            ? {
                ...item,
                translatedText: translated,
                translationStatus: 'done',
                translationError: undefined,
              }
            : item
        );
        setSegments([...segmentsRef.current]);
        if (phaseRef.current === 'COMPLETED' && !isDemoSessionRef.current) {
          void persistCurrentRecordRef
            .current({ segments: [...segmentsRef.current] })
            .catch(() => {});
        }
      } catch (err) {
        console.warn('[FlashNote] segment translation failed:', err);
        if (sessionGenerationRef.current !== gen) return;
        const hint = formatTranslationErrorHint(err);
        segmentsRef.current = segmentsRef.current.map((item) =>
          item.id === seg.id
            ? { ...item, translationStatus: 'error', translationError: hint }
            : item
        );
        setSegments([...segmentsRef.current]);
        if (phaseRef.current === 'COMPLETED' && !isDemoSessionRef.current) {
          void persistCurrentRecordRef
            .current({ segments: [...segmentsRef.current] })
            .catch(() => {});
        }
      }
    });
  }, []);

  const enqueueEcoUtterance = useCallback(
    (
      wavBase64: string,
      startOffsetMs: number,
      hasOverlapWithPrevious = false
    ) => {
      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) return;
      const gen = sessionGenerationRef.current;
      const seq = ++ecoSeqRef.current;

      setPendingEcoUtterances((n) => n + 1);
      ecoQueueRef.current.enqueue(async () => {
        try {
          const preceding = segmentsRef.current
            .filter((s) => (ecoMetaMapRef.current.get(s.id)?.seq ?? -1) < seq)
            .sort(
              (a, b) =>
                (ecoMetaMapRef.current.get(a.id)?.seq ?? 0) -
                (ecoMetaMapRef.current.get(b.id)?.seq ?? 0)
            );
          const immediatePrev = preceding.find(
            (s) => ecoMetaMapRef.current.get(s.id)?.seq === seq - 1
          );
          const recentContext = preceding.slice(-3).map((s) => s.verbatimText);

          const result = await transcribeAndTranslateWavEco({
            apiKey,
            wavBase64,
            inputLanguage: settingsRef.current.inputLanguage,
            targetLanguage: settingsRef.current.targetLanguage,
            customVocabulary: settingsRef.current.customVocabulary,
            recentContext,
            overlapFromPrevious: Boolean(hasOverlapWithPrevious && immediatePrev),
          });
          if (sessionGenerationRef.current !== gen) return;

          let verbatimText = result.verbatimText;
          if (!verbatimText) return;

          if (hasOverlapWithPrevious) {
            const prevNow = segmentsRef.current.find(
              (s) => ecoMetaMapRef.current.get(s.id)?.seq === seq - 1
            );
            if (prevNow) {
              verbatimText = trimBoundaryOverlap(prevNow.verbatimText, verbatimText);
              if (!verbatimText) return;
            }
          }

          const hasValidTranslation =
            Boolean(result.translatedText) && !result.translationFailed;
          const newSegment: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: startOffsetMs,
            formattedTime: formatElapsedTimestamp(startOffsetMs),
            verbatimText,
            translatedText: hasValidTranslation ? result.translatedText : '',
            translationStatus: hasValidTranslation ? 'done' : 'error',
            ...(!hasValidTranslation
              ? { translationError: '未能產出目標語言譯文' }
              : {}),
            detectedLanguage: result.detectedLanguage,
          };
          ecoMetaMapRef.current.set(newSegment.id, { seq, hasOverlapWithPrevious });

          let updated = [...segmentsRef.current, newSegment].sort(
            (a, b) =>
              (ecoMetaMapRef.current.get(a.id)?.seq ?? a.timestampMs) -
              (ecoMetaMapRef.current.get(b.id)?.seq ?? b.timestampMs)
          );

          const nextSeg = updated.find(
            (s) => ecoMetaMapRef.current.get(s.id)?.seq === seq + 1
          );
          if (
            nextSeg &&
            ecoMetaMapRef.current.get(nextSeg.id)?.hasOverlapWithPrevious
          ) {
            const trimmedNext = trimBoundaryOverlap(
              newSegment.verbatimText,
              nextSeg.verbatimText
            );
            if (!trimmedNext) {
              ecoMetaMapRef.current.delete(nextSeg.id);
              updated = updated.filter((s) => s.id !== nextSeg.id);
            } else if (trimmedNext !== nextSeg.verbatimText) {
              updated = updated.map((s) =>
                s.id === nextSeg.id ? { ...s, verbatimText: trimmedNext } : s
              );
            }
          }

          segmentsRef.current = updated;
          setSegments(updated);
        } catch (err) {
          if (sessionGenerationRef.current !== gen) return;
          setErrorBanner(
            err instanceof Error
              ? `省額度語句轉譯失敗：${err.message}`
              : '省額度語句轉譯失敗，請檢查網路或 API Key。'
          );
        } finally {
          if (sessionGenerationRef.current === gen) {
            setPendingEcoUtterances((n) => Math.max(0, n - 1));
          }
        }
      });
    },
    []
  );

  const resetSessionWorkspace = useCallback(() => {
    clearDemoTimers();
    sessionGenerationRef.current += 1;
    ecoSeqRef.current = 0;
    ecoMetaMapRef.current.clear();
    setIsDemoSession(false);
    const freshId = crypto.randomUUID();
    const now = Date.now();
    setSessionId(freshId);
    setSessionCreatedAt(now);
    setSessionMode(settingsRef.current.transcriptionMode);
    segmentsRef.current = [];
    setSegments([]);
    setInterimText('');
    setSummaryMarkdown('');
    setChatMessages([]);
    setElapsedMs(0);
    setAudioRms(0);
    setIsVadSpeaking(false);
    setVadSavedPercent(0);
    setPendingEcoUtterances(0);
    setLatencyMetrics(undefined);
    setErrorBanner('');
    setStatusNotice('');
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
    const activeMode = settingsRef.current.transcriptionMode;
    const useVad = settingsRef.current.vadEnabled;
    recordingModeRef.current = activeMode;
    setSessionMode(activeMode);

    setPhase('CONNECTING');
    setErrorBanner('');

    const startedAt = Date.now();
    recordingStartAtRef.current = startedAt;
    setSessionCreatedAt(startedAt);

    ringBufferRef.current.clear();
    liveVadGateRef.current = null;
    ecoSegmenterRef.current = null;

    const audioCapture = new MobileAudioCapture();
    audioCaptureRef.current = audioCapture;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      setElapsedMs(Date.now() - recordingStartAtRef.current);
    }, 200);

    // Branch 1: Quota-Saver ("超省額度") Mode — Local VAD sentence slicing + single-call Flash-Lite (~80% cheaper)
    if (activeMode === 'eco') {
      const ecoSegmenter = new EcoVadSegmenter({
        onUtteranceWav: ({ wavBase64, startOffsetMs, hasOverlapWithPrevious }) => {
          enqueueEcoUtterance(wavBase64, startOffsetMs, hasOverlapWithPrevious);
        },
        onActivityChange: (speaking, savedPct) => {
          setIsVadSpeaking(speaking);
          setVadSavedPercent(savedPct);
        },
      });
      ecoSegmenterRef.current = ecoSegmenter;

      try {
        await audioCapture.start(
          (chunk) => {
            setAudioRms(chunk.rms);
            const offsetMs = Math.max(0, Date.now() - recordingStartAtRef.current);
            ecoSegmenter.processChunk(chunk, offsetMs);
          },
          (locked) => setIsWakeLockActive(locked)
        );
        setPhase('RECORDING');
      } catch (err) {
        if (timerIntervalRef.current) {
          clearInterval(timerIntervalRef.current);
          timerIntervalRef.current = null;
        }
        await audioCapture.stop();
        ecoSegmenterRef.current = null;
        setAudioRms(0);
        setPhase('IDLE');
        setErrorBanner(
          err instanceof Error ? err.message : '啟動麥克風失敗，請確認錄音權限。'
        );
      }
      return;
    }

    // Branch 2: Ultra-Fast Verbatim ("極速逐字") Mode — Gemini Transcribe Live 1 WebSocket + Optional Local VAD Gate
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
          if (useVad) {
            const vadGate = new LiveVadStreamGate({
              onForwardChunk: (b64, rms) => transcriber.sendPcmChunk(b64, rms),
              onSilencePause: () => transcriber.notifySilencePause(),
              onGateStateChange: (speaking, savedPct) => {
                setIsVadSpeaking(speaking);
                setVadSavedPercent(savedPct);
              },
            });
            liveVadGateRef.current = vadGate;
            ringBufferRef.current.attachConsumerAndFlush((chunk) => {
              vadGate.processChunk(chunk);
            });
          } else {
            setIsVadSpeaking(true);
            ringBufferRef.current.attachConsumerAndFlush((chunk) => {
              transcriber.sendPcmChunk(chunk.base64Pcm, chunk.rms);
            });
          }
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
        onUsage: (delta) => {
          usageMonitor.recordUsage(delta);
        },
        onError: (err) => {
          setErrorBanner(err.message);
        },
      },
    });
    transcriberRef.current = transcriber;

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
      liveVadGateRef.current = null;
      ringBufferRef.current.clear();
      setAudioRms(0);
      setPhase('IDLE');
      setErrorBanner(
        err instanceof Error ? err.message : '啟動麥克風或 Gemini 連線失敗。'
      );
    }
  }, [enqueueEcoUtterance, enqueueSegmentTranslation, resetSessionWorkspace]);

  const handleStopRecording = useCallback(async () => {
    if (isDemoSession) {
      clearDemoTimers();
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      setInterimText('');
      setAudioRms(0);
      setIsVadSpeaking(false);
      setPendingEcoUtterances(0);
      setPhase('FINALIZING');
      setActiveTab('summary');
      setIsSummarizing(true);
      const demoMode = recordingModeRef.current;
      const demoSummary =
        demoMode === 'eco'
          ? `### 💡 主要重點
- **超省額度模式**結合「本地 VAD 停頓斷句」與 **Gemini 3.5 Flash-Lite** 單次合併轉譯，省下約 **80% API 額度**。
- 每月 **$10 USD** 預算即可錄製長達 **75 ～ 100 小時**的課程、演講與會議。

### 📌 細節整理
- 靜音與停頓期間完全不送出任何封包（0 Token 消耗），並內建 **600ms 預緩衝**確保開口首字不漏聽。
- 每講完一句話約 1 秒內即同步貼出「原音逐字稿 ＋ 台灣繁體中文譯文」，按下停止同樣於 **2 秒內**產出重點摘要。

### 🔍 專有名詞
- **Flash-Lite 音訊單價**：僅 $0.30 / 百萬 Tokens（較專用串流模型便宜逾 10 倍）。
- **省流效率**：本次示範自動過濾了 **42%** 的靜音空檔。`
          : `### 💡 主要重點
- 行動端錄音架構採用 **Gemini Transcribe Live 1** 即時串流搭配**本地 VAD 靜音過濾**，停止後 **2 秒內**完成全套輸出。
- 透過「邊錄邊逐句翻譯」與靜音自動暫停封包機制，兼顧 0.2 秒逐字跳動體驗與省流效益。

### 📌 細節整理
- 本地 VAD 內建 **600ms 前置緩衝**，有人說話時逐字串流，安靜滿 700ms 自動暫停傳送音訊封包。
- 每句定稿當下即由 **Gemini 3.5 Flash-Lite** 背景同步整理為繁體中文，兼顧原音忠實度與閱讀流暢度。

### 🔍 專有名詞
- **16kHz 16-bit PCM**：Gemini Live API 最佳低延遲串流音訊規格。
- **VAD 靜音節省**：自動省下課堂與會議中 **25% ～ 45%** 的無效空錄 Token。`;

      setTimeout(async () => {
        setSummaryMarkdown(demoSummary);
        setIsSummarizing(false);
        const metrics: LatencyMetrics = {
          stopToTranscriptMs: 180,
          stopToCompleteMs: 1120,
          vadSavedPercent: 42,
        };
        setLatencyMetrics(metrics);
        setPhase('COMPLETED');
        await persistCurrentRecord({
          transcriptionMode: demoMode,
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
    setIsVadSpeaking(false);
    setIsSummarizing(true);
    setActiveTab('summary');

    const stopwatchTimer = setInterval(() => {
      setFinalizingTickMs(Math.round(performance.now() - tStop));
    }, 80);

    const activeMode = recordingModeRef.current;
    let capturedVadSavedPercent: number | undefined;

    try {
      const activeCapture = audioCaptureRef.current;
      const fallbackWavBase64 = activeCapture?.exportFallbackWavBase64() ?? null;
      await activeCapture?.stop();
      activeCapture?.clearFallbackBuffer();
      audioCaptureRef.current = null;
      ringBufferRef.current.clear();

      const apiKey = settingsRef.current.apiKey.trim();

      if (activeMode === 'eco') {
        if (ecoSegmenterRef.current) {
          ecoSegmenterRef.current.flushRemaining();
          capturedVadSavedPercent = ecoSegmenterRef.current.getSavedPercent();
          ecoSegmenterRef.current = null;
        }
        await ecoQueueRef.current.waitForIdle(3600);
        setPendingEcoUtterances(0);

        if (segmentsRef.current.length === 0 && fallbackWavBase64 && apiKey) {
          const recovered = await transcribeAndTranslateWavEco({
            apiKey,
            wavBase64: fallbackWavBase64,
            inputLanguage: settingsRef.current.inputLanguage,
            targetLanguage: settingsRef.current.targetLanguage,
            customVocabulary: settingsRef.current.customVocabulary,
          });
          if (recovered.verbatimText) {
            const hasValidTranslation =
              Boolean(recovered.translatedText) && !recovered.translationFailed;
            const recoveredSeg: TranscriptSegment = {
              id: crypto.randomUUID(),
              timestampMs: 0,
              formattedTime: '00:00',
              verbatimText: recovered.verbatimText,
              translatedText: hasValidTranslation ? recovered.translatedText : '',
              translationStatus: hasValidTranslation ? 'done' : 'error',
              ...(!hasValidTranslation
                ? { translationError: '未能產出目標語言譯文' }
                : {}),
              detectedLanguage: recovered.detectedLanguage,
            };
            segmentsRef.current = [recoveredSeg];
            setSegments([recoveredSeg]);
          }
        }
      } else {
        if (liveVadGateRef.current) {
          capturedVadSavedPercent = liveVadGateRef.current.getSavedPercent();
          liveVadGateRef.current = null;
        }

        if (transcriberRef.current) {
          await transcriberRef.current.stopAndFlush();
          transcriberRef.current = null;
        }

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
      }

      const stopToTranscriptMs = Math.round(performance.now() - tStop);

      if (apiKey) {
        const failedSegs = segmentsRef.current.filter(
          (s) => s.translationStatus === 'error'
        );
        if (failedSegs.length > 0 && failedSegs.length <= 5) {
          const failedIds = new Set(failedSegs.map((s) => s.id));
          segmentsRef.current = segmentsRef.current.map((s) =>
            failedIds.has(s.id)
              ? { ...s, translationStatus: 'pending', translationError: undefined }
              : s
          );
          setSegments([...segmentsRef.current]);
          for (const seg of failedSegs) {
            enqueueSegmentTranslation(seg);
          }
        }
      }

      let finalSummary = '';
      await Promise.all([
        translationQueueRef.current.waitForIdle(4500),
        streamStructuredSummary({
          apiKey,
          segments: segmentsRef.current,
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
        ...(capturedVadSavedPercent !== undefined
          ? { vadSavedPercent: capturedVadSavedPercent }
          : {}),
      };

      setSummaryMarkdown(finalSummary);
      setLatencyMetrics(metrics);
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');

      await persistCurrentRecord({
        durationMs: finalDurationMs,
        transcriptionMode: activeMode,
        segments: [...segmentsRef.current],
        summaryMarkdown: finalSummary,
        latencyMetrics: metrics,
      });
    } catch (err) {
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');
      setErrorBanner(
        err instanceof Error ? err.message : '產出總結時發生錯誤，請檢查網路或 API Key。'
      );
    } finally {
      clearInterval(stopwatchTimer);
      setIsSummarizing(false);
      setPendingEcoUtterances(0);
    }
  }, [
    clearDemoTimers,
    enqueueSegmentTranslation,
    isDemoSession,
    persistCurrentRecord,
  ]);

  const handleRunInteractiveDemo = useCallback(() => {
    resetSessionWorkspace();
    const demoMode = settingsRef.current.transcriptionMode;
    recordingModeRef.current = demoMode;
    setSessionMode(demoMode);
    setIsDemoSession(true);
    setPhase('RECORDING');
    setIsVadSpeaking(true);
    const startedAt = Date.now();
    recordingStartAtRef.current = startedAt;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      setElapsedMs(Date.now() - recordingStartAtRef.current);
      setAudioRms(0.22 + Math.random() * 0.52);
    }, 150);

    if (demoMode === 'eco') {
      const t1 = setTimeout(() => {
        setIsVadSpeaking(false);
        setVadSavedPercent(31);
        setPendingEcoUtterances(1);
      }, 1150);

      const t2 = setTimeout(() => {
        setPendingEcoUtterances(0);
        const seg1: TranscriptSegment = {
          id: crypto.randomUUID(),
          timestampMs: 1200,
          formattedTime: '00:01',
          verbatimText:
            'In Quota-Saver mode, local VAD slices each spoken sentence and skips silent gaps completely.',
          translatedText:
            '在超省額度模式下，本地 VAD 會自動切出每句人聲並完全跳過靜音空檔。',
          translationStatus: 'done',
          detectedLanguage: 'en-US',
        };
        segmentsRef.current = [seg1];
        setSegments([seg1]);
      }, 1850);

      const t3 = setTimeout(() => {
        setIsVadSpeaking(true);
      }, 2250);

      const t4 = setTimeout(() => {
        setIsVadSpeaking(false);
        setVadSavedPercent(42);
        const seg2: TranscriptSegment = {
          id: crypto.randomUUID(),
          timestampMs: 3200,
          formattedTime: '00:03',
          verbatimText:
            'Gemini 3.5 Flash-Lite 一次完成逐字稿跟繁中翻譯，每月 10 美金就能錄超過 80 小時。',
          translatedText:
            '由 Gemini 3.5 Flash-Lite 單次合併完成逐字稿與繁體中文翻譯，每月 $10 美金即可錄製超過 80 小時。',
          translationStatus: 'done',
          detectedLanguage: 'cmn-Hant-TW',
        };
        segmentsRef.current = [...segmentsRef.current, seg2];
        setSegments([...segmentsRef.current]);
      }, 3300);

      demoTimersRef.current.push(t1, t2, t3, t4);
      return;
    }

    const t1 = setTimeout(() => {
      setInterimText('Okay team, let us review the mobile latency target...');
    }, 300);

    const t2 = setTimeout(() => {
      setInterimText('');
      setIsVadSpeaking(false);
      setVadSavedPercent(28);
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
      setIsVadSpeaking(true);
      setInterimText('所以我們用 Transcribe Live 1 搭配本地 VAD 靜音省流...');
    }, 2100);

    const t4 = setTimeout(() => {
      setInterimText('');
      setIsVadSpeaking(false);
      setVadSavedPercent(42);
      const seg2: TranscriptSegment = {
        id: crypto.randomUUID(),
        timestampMs: 3200,
        formattedTime: '00:03',
        verbatimText:
          '所以我們直接用 Gemini Transcribe Live 1 搭配本地 VAD 過濾靜音，再由 Flash-Lite 逐句翻成繁體中文。',
        translatedText:
          '因此我們直接採用 Gemini Transcribe Live 1 搭配本地 VAD 自動過濾靜音封包，並由 Flash-Lite 背景逐句整理為繁體中文。',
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
        s.id === segmentId
          ? { ...s, translationStatus: 'pending', translationError: undefined }
          : s
      );
      setSegments([...segmentsRef.current]);
      enqueueSegmentTranslation(target);
    },
    [enqueueSegmentTranslation]
  );

  const handleRetryAllFailedTranslations = useCallback(() => {
    const failed = segmentsRef.current.filter(
      (s) => s.translationStatus === 'error'
    );
    if (failed.length === 0) return;
    const failedIds = new Set(failed.map((s) => s.id));
    segmentsRef.current = segmentsRef.current.map((s) =>
      failedIds.has(s.id)
        ? { ...s, translationStatus: 'pending', translationError: undefined }
        : s
    );
    setSegments([...segmentsRef.current]);
    for (const seg of failed) {
      enqueueSegmentTranslation(seg);
    }
  }, [enqueueSegmentTranslation]);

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
            '根據錄音內容，系統透過**本地 VAD 靜音過濾**消除空錄消耗，並支援切換「極速逐字」與「超省額度（省 ~80%）」雙模式，按下停止皆於 **5 秒內**完成總結。';
          const finalChat = [
            ...chatMessages,
            userMsg,
            { ...placeholderMsg, content: demoReply },
          ];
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
      inputLanguage: settings.inputLanguage,
      transcriptionMode: sessionMode,
      targetLanguage: settings.targetLanguage,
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
    sessionMode,
    settings.inputLanguage,
    settings.targetLanguage,
    summaryMarkdown,
  ]);

  const handleSelectHistoryRecord = useCallback((rec: RecordingSessionRecord) => {
    sessionGenerationRef.current += 1;
    isDemoSessionRef.current = false;
    setIsDemoSession(false);
    setSessionId(rec.id);
    setSessionCreatedAt(rec.createdAt);
    setSessionMode(rec.transcriptionMode ?? 'live');
    const normalizedSegments: TranscriptSegment[] = rec.segments.map((seg) =>
      seg.translationStatus === 'pending' && !seg.translatedText
        ? {
            ...seg,
            translationStatus: 'error',
            translationError: '上次未完成翻譯，請點擊重試',
          }
        : seg
    );
    segmentsRef.current = normalizedSegments;
    setSegments(normalizedSegments);
    setInterimText('');
    setSummaryMarkdown(rec.summaryMarkdown);
    setChatMessages(rec.chatMessages);
    setElapsedMs(rec.durationMs);
    setLatencyMetrics(rec.latencyMetrics);
    setErrorBanner('');
    phaseRef.current = 'COMPLETED';
    setPhase('COMPLETED');
    setActiveTab(rec.summaryMarkdown ? 'summary' : 'transcript');
  }, []);

  const hasContent = segments.length > 0 || Boolean(summaryMarkdown);
  const isRecordingActive = phase === 'CONNECTING' || phase === 'RECORDING';

  const renderLiveTelemetryChip = () => {
    if (statusNotice) {
      return <span className="telemetry-chip is-working">{statusNotice}</span>;
    }
    if (sessionMode === 'eco') {
      return (
        <span className="telemetry-chip is-eco">
          <Leaf size={12} />
          {isVadSpeaking
            ? '省額度・收音中'
            : pendingEcoUtterances > 0
            ? 'Flash-Lite 轉譯中'
            : vadSavedPercent > 0
            ? `省額度・省流 ${vadSavedPercent}%`
            : '省額度・靜音待命'}
        </span>
      );
    }
    if (phase === 'CONNECTING') {
      return <span className="telemetry-chip is-live">連線握手中</span>;
    }
    if (settings.vadEnabled && !isVadSpeaking) {
      return (
        <span className="telemetry-chip is-eco">
          <ShieldCheck size={12} />
          {vadSavedPercent > 0 ? `VAD 省流 ${vadSavedPercent}%` : 'VAD 靜音省流'}
        </span>
      );
    }
    return <span className="telemetry-chip is-live">LIVE 串流中</span>;
  };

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
            id="btn-open-usage-monitor"
            type="button"
            className={`icon-btn usage-pill-btn ${
              usageSnapshot.budgetStatus === 'exceeded'
                ? 'is-exceeded'
                : usageSnapshot.budgetStatus === 'warning'
                ? 'is-warning'
                : ''
            }`}
            onClick={() => setIsUsageMonitorOpen(true)}
            aria-label={`API 本月用量 ${formatUsd(usageSnapshot.month.usdCost, 'pill')}`}
            title={`本月預估 API 用量 ${formatUsd(usageSnapshot.month.usdCost, 'full')}${
              usageSnapshot.config.monthlyBudgetUsd > 0
                ? ` / 預算 $${usageSnapshot.config.monthlyBudgetUsd.toFixed(2)}`
                : ''
            }（點擊開啟詳細監測）`}
          >
            <Coins size={14} />
            <span className="usage-pill-amount">
              {formatUsd(usageSnapshot.month.usdCost, 'pill')}
            </span>
            {isRecordingActive && <span className="usage-live-dot" aria-hidden="true" />}
          </button>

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
              ).toFixed(1)}s / 總結與翻譯全部完成 ${(
                latencyMetrics.stopToCompleteMs / 1000
              ).toFixed(1)}s${
                latencyMetrics.vadSavedPercent
                  ? ` / 本地 VAD 節省 ${latencyMetrics.vadSavedPercent}% 音訊`
                  : ''
              }`}
            >
              <Zap size={12} />
              {(latencyMetrics.stopToCompleteMs / 1000).toFixed(1)}s 完成
              {latencyMetrics.vadSavedPercent !== undefined &&
                latencyMetrics.vadSavedPercent > 0 &&
                ` · 省流 ${latencyMetrics.vadSavedPercent}%`}
            </span>
          )}

          {isRecordingActive && renderLiveTelemetryChip()}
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
              {settings.transcriptionMode === 'eco' ? (
                <Leaf size={26} style={{ color: 'var(--signal-fast)' }} />
              ) : (
                <Mic size={26} />
              )}
            </div>
            <h2 className="empty-headline">邊錄邊轉・停止 5 秒內極速總結</h2>
            <p className="empty-desc">
              {settings.transcriptionMode === 'eco'
                ? '目前為「超省額度模式」：本地 VAD 偵測停頓斷句並跳過靜音，由 Flash-Lite 一次完成逐字稿與繁中翻譯（省 ~80% 額度），停止後由 Gemini 4 Hydrogen 串流重點摘要。'
                : '直連 Gemini Transcribe Live 1 與本地 VAD 靜音省流引擎，邊講邊產出原音逐字稿與繁體中文翻譯；按下停止即由 Gemini 4 Hydrogen 串流重點摘要與追問。'}
            </p>
            <div className="spec-row">
              <span className="spec-tag">
                {settings.transcriptionMode === 'eco'
                  ? '🌱 Flash-Lite 合併轉譯 (省 ~80%)'
                  : '⚡ Live 逐字串流'}
              </span>
              <span className="spec-tag">🛡️ 本地 VAD 靜音省流</span>
              <span className="spec-tag">同步繁體中文對照</span>
            </div>
            <button
              id="btn-run-demo"
              type="button"
              className="secondary-pill-btn"
              onClick={handleRunInteractiveDemo}
            >
              <Play size={13} fill="currentColor" />
              免麥克風・3 秒預覽{settings.transcriptionMode === 'eco' ? '超省額度' : '極速串流'}體驗
            </button>
          </div>
        ) : activeTab === 'transcript' ? (
          <BilingualTranscriptList
            segments={segments}
            interimText={interimText}
            phase={phase}
            targetLanguage={settings.targetLanguage}
            transcriptionMode={sessionMode}
            vadEnabled={settings.vadEnabled}
            isVadSpeaking={isVadSpeaking}
            pendingEcoUtterances={pendingEcoUtterances}
            viewMode={viewMode}
            onChangeViewMode={setViewMode}
            onRetryTranslation={handleRetryTranslation}
            onRetryAllFailed={handleRetryAllFailedTranslations}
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
        transcriptionMode={settings.transcriptionMode}
        vadEnabled={settings.vadEnabled}
        isVadSpeaking={isVadSpeaking}
        vadSavedPercent={vadSavedPercent}
        onChangeInputLanguage={(nextMode: InputLanguageMode) => {
          const updated: AppSettings = { ...settings, inputLanguage: nextMode };
          settingsRef.current = updated;
          setSettings(updated);
          saveAppSettings(updated);
        }}
        onChangeTranscriptionMode={(nextMode: TranscriptionMode) => {
          const updated: AppSettings = { ...settings, transcriptionMode: nextMode };
          settingsRef.current = updated;
          setSettings(updated);
          saveAppSettings(updated);
          if (phase === 'IDLE' && !hasContent) {
            setSessionMode(nextMode);
          }
          showToast(
            nextMode === 'eco'
              ? '已切換至「超省額度模式」（省 ~80% Token）'
              : '已切換至「極速逐字模式」'
          );
        }}
        onToggleVadEnabled={() => {
          const nextVad = !settings.vadEnabled;
          const updated: AppSettings = { ...settings, vadEnabled: nextVad };
          settingsRef.current = updated;
          setSettings(updated);
          saveAppSettings(updated);
          showToast(
            nextVad ? '已開啟本地 VAD 靜音自動省流' : '已關閉 VAD（持續傳送完整音訊）'
          );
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
            settingsRef.current = next;
            setSettings(next);
            saveAppSettings(next);
            if (phase === 'IDLE' && !hasContent) {
              setSessionMode(next.transcriptionMode);
            }
            setErrorBanner('');
            showToast('設定已儲存於本機');
          }}
          onClose={() => setIsSettingsOpen(false)}
        />
      )}

      {isUsageMonitorOpen && (
        <UsageMonitorModal
          isOpen={isUsageMonitorOpen}
          snapshot={usageSnapshot}
          isRecordingActive={isRecordingActive}
          onClose={() => setIsUsageMonitorOpen(false)}
          onUpdateMonthlyBudget={(usd) => usageMonitor.updateMonthlyBudget(usd)}
          onUpdateModelPricing={(model, partial) =>
            usageMonitor.updateModelPricing(model, partial)
          }
          onResetPricing={() => {
            usageMonitor.resetPricingToDefaults();
            showToast('已還原官方預設單價並重算費用');
          }}
          onResetUsage={() => {
            usageMonitor.resetUsageLedger();
            showToast('已歸零 API 用量統計');
          }}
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
