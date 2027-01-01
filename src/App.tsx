import React, { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import {
  Check,
  Clock,
  Coins,
  Leaf,
  Mic,
  Pencil,
  Play,
  Settings,
  ShieldCheck,
  Upload,
  Zap,
} from 'lucide-react';
import {
  FAST_TEXT_MODEL,
  LIVE_TRANSCRIBE_MODEL,
  SUMMARY_AND_QA_MODEL,
  getGeminiModelDisplayName,
} from './config/geminiConfig';
import { BilingualTranscriptList } from './components/BilingualTranscriptList';
import { HistoryDrawer } from './components/HistoryDrawer';
import { RecorderDock } from './components/RecorderDock';
import { SettingsModal } from './components/SettingsModal';
import { SummaryAndChatPanel } from './components/SummaryAndChatPanel';
import { UsageMonitorModal } from './components/UsageMonitorModal';
import {
  MobileAudioCapture,
  PreConnectRingBuffer,
  type AudioInterruptionEvent,
  type PcmChunkEvent,
} from './services/audioCapture';
import { prepareAudioFileForTranscription } from './services/audioImport';
import {
  formatTranslationErrorHint,
  ParallelTranslationQueue,
  parseCustomVocabularyTerms,
  streamFollowUpAnswer,
  streamStructuredSummary,
  transcribeAndTranslateWavEco,
  transcribeWavFallbackFast,
  translateSegmentBatch,
  trimBoundaryOverlap,
  type ContextPair,
  type RetryEventInfo,
} from './services/geminiTextService';
import { logInterimCommit } from './services/debugLogger';
import { GeminiLiveTranscriber } from './services/liveTranscriber';
import { pwaUpdateGuard } from './services/pwaUpdateGuard';
import {
  appendCommittedSegment,
  patchSegmentById,
  shouldTranslateSegment,
  TranslationBatchScheduler,
  upsertEcoSegmentSorted,
} from './services/transcriptStore';
import {
  clearAllSessionRecords,
  deleteSessionRecord,
  listSessionRecords,
  loadAppSettings,
  normalizeLoadedSegments,
  saveAppSettings,
  saveSessionRecord,
} from './services/storage';
import {
  USAGE_CONFIG_STORAGE_KEY,
  USAGE_LEDGER_STORAGE_KEY,
  formatUsd,
  usageMonitor,
} from './services/usageMonitor';
import { EcoVadSegmenter, LiveVadStreamGate } from './services/vadEngine';
import {
  resolveBcp47LanguageCodes,
  type ApiRateTier,
  type AppSettings,
  type ChatMessage,
  type InputLanguageMode,
  type LatencyMetrics,
  type RecorderPhase,
  type RecordingSessionRecord,
  type TargetLanguage,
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
import {
  formatElapsedTimestamp,
  normalizeAudioRmsForMeter,
  shouldRenderAudioRmsChange,
} from './utils/pcmUtils';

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

  const firstValidSeg = segments.find((s) => !s.audioRetryPending);
  const candidate =
    summaryLines[0] ||
    firstValidSeg?.translatedText ||
    firstValidSeg?.verbatimText ||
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
    () => settings.transcriptionMode
  );
  const [sessionInputLanguage, setSessionInputLanguage] = useState<InputLanguageMode>(
    () => settings.inputLanguage
  );
  const [sessionTargetLanguage, setSessionTargetLanguage] = useState<TargetLanguage>(
    () => settings.targetLanguage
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
  const [rateLimitNotice, setRateLimitNotice] = useState<string>('');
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
  const [customTitle, setCustomTitle] = useState<string>('');
  const [isEditingTitle, setIsEditingTitle] = useState<boolean>(false);
  const [titleDraft, setTitleDraft] = useState<string>('');
  const [sessionCostUsd, setSessionCostUsd] = useState<number>(0);
  const [isImportingAudio, setIsImportingAudio] = useState<boolean>(false);

  const subscribePwaUpdate = useCallback(
    (listener: () => void) => pwaUpdateGuard.subscribe(listener),
    []
  );
  const getPwaUpdateSnapshot = useCallback(
    () => pwaUpdateGuard.isUpdateAvailable(),
    []
  );
  const isPwaUpdateAvailable = useSyncExternalStore(
    subscribePwaUpdate,
    getPwaUpdateSnapshot,
    () => false
  );

  // Mutable refs for real-time audio & streaming callbacks without stale closures
  const segmentsRef = useRef<TranscriptSegment[]>([]);
  const interimTextRef = useRef<string>('');
  const settingsRef = useRef<AppSettings>(settings);
  const phaseRef = useRef<RecorderPhase>(phase);
  const sessionIdRef = useRef<string>(sessionId);
  const sessionCreatedAtRef = useRef<number>(sessionCreatedAt);
  const sessionModeRef = useRef<TranscriptionMode>(sessionMode);
  const sessionInputLanguageRef = useRef<InputLanguageMode>(sessionInputLanguage);
  const sessionTargetLanguageRef = useRef<TargetLanguage>(sessionTargetLanguage);
  const summaryMarkdownRef = useRef<string>(summaryMarkdown);
  const isSummarizingRef = useRef<boolean>(isSummarizing);
  const chatMessagesRef = useRef<ChatMessage[]>(chatMessages);
  const isAskingQuestionRef = useRef<boolean>(isAskingQuestion);
  const elapsedMsRef = useRef<number>(elapsedMs);
  const latencyMetricsRef = useRef<LatencyMetrics | undefined>(latencyMetrics);
  const isDemoSessionRef = useRef<boolean>(isDemoSession);
  const customTitleRef = useRef<string>(customTitle);
  const sessionCostUsdRef = useRef<number>(sessionCostUsd);
  const isImportingAudioRef = useRef<boolean>(isImportingAudio);
  const isSettingsOpenRef = useRef<boolean>(isSettingsOpen);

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
  const failedEcoWavMapRef = useRef<
    Map<
      string,
      {
        wavBase64: string;
        startOffsetMs: number;
        hasOverlapWithPrevious: boolean;
        seq: number;
      }
    >
  >(new Map());
  const retryingEcoIdsRef = useRef<Set<string>>(new Set());
  const inFlightTranslationIdsRef = useRef<Set<string>>(new Set());
  const translationBatcherRef = useRef<TranslationBatchScheduler | null>(null);
  const lastRenderedSecRef = useRef<number>(-1);
  const lastRenderedRmsRef = useRef<number>(0);
  const updateAudioRmsThrottled = useCallback((rms: number) => {
    const safeRms = Number.isFinite(rms) && rms > 0 ? rms : 0;
    const prev = lastRenderedRmsRef.current;
    if (!shouldRenderAudioRmsChange(prev, safeRms)) return;
    const nextRendered = normalizeAudioRmsForMeter(safeRms) === 0 ? 0 : safeRms;
    lastRenderedRmsRef.current = nextRendered;
    setAudioRms(nextRendered);
  }, []);
  const createRateLimitedQueue = useCallback(
    (label: 'translation' | 'eco', tier: ApiRateTier = 'auto') => {
      const onPacingStateChange = ({
        isThrottled,
        waitMs,
      }: {
        isThrottled: boolean;
        waitMs: number;
      }) => {
        if (isThrottled && waitMs >= 1000) {
          const secs = Math.max(1, Math.ceil(waitMs / 1000));
          setRateLimitNotice((prev) =>
            prev.includes('429') ? prev : `速率保護排隊中（${secs}s）`
          );
        } else if (!isThrottled) {
          setRateLimitNotice((prev) =>
            prev.startsWith('速率保護排隊中') ? '' : prev
          );
        }
      };

      if (tier === 'paid') {
        return new ParallelTranslationQueue(3, {
          minIntervalMs: 150,
          maxRequestsPerMinute: 120,
          label,
          onPacingStateChange,
        });
      }

      return new ParallelTranslationQueue(1, {
        minIntervalMs: 4200,
        maxRequestsPerMinute: 14,
        label,
        adaptivePacing: {
          burstRequests: 4,
          burstIntervalMs: 350,
          highWaterRpm: 8,
          mediumIntervalMs: 1400,
          steadyIntervalMs: 4200,
          penaltyDurationMs: 120_000,
        },
        onPacingStateChange,
      });
    },
    []
  );
  const translationQueueRef = useRef<ParallelTranslationQueue | null>(null);
  const ecoQueueRef = useRef<ParallelTranslationQueue | null>(null);
  const currentQueueTierRef = useRef<ApiRateTier>(settings.apiRateTier ?? 'auto');
  useEffect(() => {
    const targetTier: ApiRateTier = settings.apiRateTier ?? 'auto';
    if (!translationQueueRef.current) {
      translationQueueRef.current = createRateLimitedQueue('translation', targetTier);
      currentQueueTierRef.current = targetTier;
    }
    if (!ecoQueueRef.current) {
      ecoQueueRef.current = createRateLimitedQueue('eco', targetTier);
      currentQueueTierRef.current = targetTier;
    }
    if (
      (phaseRef.current === 'IDLE' || phaseRef.current === 'COMPLETED') &&
      !translationQueueRef.current?.isBusyOrThrottled() &&
      !ecoQueueRef.current?.isBusyOrThrottled() &&
      currentQueueTierRef.current !== targetTier
    ) {
      translationQueueRef.current?.clear();
      ecoQueueRef.current?.clear();
      translationQueueRef.current = createRateLimitedQueue('translation', targetTier);
      ecoQueueRef.current = createRateLimitedQueue('eco', targetTier);
      currentQueueTierRef.current = targetTier;
    }
  }, [createRateLimitedQueue, settings.apiRateTier]);
  const sessionAbortRef = useRef<AbortController>(new AbortController());
  const qaAbortRef = useRef<AbortController | null>(null);
  const summaryAbortRef = useRef<AbortController | null>(null);
  const autoPersistTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const recordingStartAtRef = useRef<number>(0);
  const accumulatedElapsedMsRef = useRef<number>(0);
  const timerIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const demoTimersRef = useRef<Array<ReturnType<typeof setTimeout>>>([]);

  const hasContent = segments.length > 0 || Boolean(summaryMarkdown);
  const isRecordingActive =
    phase === 'CONNECTING' || phase === 'RECORDING' || phase === 'PAUSED';

  const getLiveElapsedMs = useCallback((): number => {
    if (phaseRef.current === 'PAUSED') {
      return accumulatedElapsedMsRef.current;
    }
    if (phaseRef.current === 'CONNECTING' || phaseRef.current === 'RECORDING') {
      const segmentElapsed =
        recordingStartAtRef.current > 0
          ? Math.max(0, Date.now() - recordingStartAtRef.current)
          : 0;
      return accumulatedElapsedMsRef.current + segmentElapsed;
    }
    return elapsedMsRef.current;
  }, []);

  const updateSegments = useCallback(
    (updater: (prev: TranscriptSegment[]) => TranscriptSegment[]) => {
      segmentsRef.current = updater(segmentsRef.current);
      setSegments(updater);
    },
    []
  );

  useEffect(() => {
    segmentsRef.current = segments;
  }, [segments]);

  useEffect(() => {
    interimTextRef.current = interimText;
  }, [interimText]);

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
    customTitleRef.current = customTitle;
  }, [customTitle]);

  useEffect(() => {
    sessionCostUsdRef.current = sessionCostUsd;
  }, [sessionCostUsd]);

  useEffect(() => {
    isImportingAudioRef.current = isImportingAudio;
  }, [isImportingAudio]);

  useEffect(() => {
    isSettingsOpenRef.current = isSettingsOpen;
  }, [isSettingsOpen]);

  useEffect(() => {
    pwaUpdateGuard.setAutoReloadBlocked(
      isRecordingActive ||
        isImportingAudio ||
        phase === 'FINALIZING' ||
        isSummarizing ||
        isAskingQuestion ||
        hasContent
    );
  }, [
    hasContent,
    isAskingQuestion,
    isImportingAudio,
    isRecordingActive,
    isSummarizing,
    phase,
  ]);

  useEffect(() => {
    const syncSnapshot = () => {
      setUsageSnapshot(usageMonitor.getSnapshot());
    };
    const unsubscribe = usageMonitor.subscribe(syncSnapshot);
    const unsubscribeDelta = usageMonitor.subscribeDelta((_delta, costUsd) => {
      if (
        costUsd > 0 &&
        !isDemoSessionRef.current &&
        !isSettingsOpenRef.current &&
        (phaseRef.current !== 'IDLE' ||
          segmentsRef.current.length > 0 ||
          isImportingAudioRef.current)
      ) {
        sessionCostUsdRef.current += costUsd;
        setSessionCostUsd(sessionCostUsdRef.current);
      }
    });
    const handleVisibility = () => {
      if (document.visibilityState === 'visible') {
        usageMonitor.refreshDateBoundary();
      }
    };
    const handleStorage = (event: StorageEvent) => {
      if (
        event.key === null ||
        event.key === USAGE_LEDGER_STORAGE_KEY ||
        event.key === USAGE_CONFIG_STORAGE_KEY
      ) {
        usageMonitor.reloadFromStorage();
      }
    };
    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener('storage', handleStorage);
    return () => {
      unsubscribe();
      unsubscribeDelta();
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('storage', handleStorage);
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

  const cancelAutoPersist = useCallback(() => {
    if (autoPersistTimerRef.current) {
      clearTimeout(autoPersistTimerRef.current);
      autoPersistTimerRef.current = null;
    }
  }, []);

  const abortActiveAsyncWork = useCallback(() => {
    clearDemoTimers();
    cancelAutoPersist();
    sessionAbortRef.current.abort();
    sessionAbortRef.current = new AbortController();
    translationBatcherRef.current?.clear();
    inFlightTranslationIdsRef.current.clear();
    setRateLimitNotice('');
    if (qaAbortRef.current) {
      qaAbortRef.current.abort();
      qaAbortRef.current = null;
    }
    if (summaryAbortRef.current) {
      summaryAbortRef.current.abort();
      summaryAbortRef.current = null;
    }
    const tier: ApiRateTier = settingsRef.current.apiRateTier ?? 'auto';
    translationQueueRef.current?.clear();
    ecoQueueRef.current?.clear();
    translationQueueRef.current = createRateLimitedQueue('translation', tier);
    ecoQueueRef.current = createRateLimitedQueue('eco', tier);
    currentQueueTierRef.current = tier;
  }, [cancelAutoPersist, clearDemoTimers, createRateLimitedQueue]);

  useEffect(() => {
    return () => {
      abortActiveAsyncWork();
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
      void audioCaptureRef.current?.stop();
      transcriberRef.current?.close();
    };
  }, [abortActiveAsyncWork]);

  const persistCurrentRecord = useCallback(
    async (
      overrides?: Partial<RecordingSessionRecord>,
      expectedGen?: number
    ) => {
      if (isDemoSessionRef.current) return;
      if (
        expectedGen !== undefined &&
        expectedGen !== sessionGenerationRef.current
      ) {
        return;
      }

      const currentSegments = overrides?.segments ?? segmentsRef.current;
      const currentSummary =
        overrides?.summaryMarkdown ?? summaryMarkdownRef.current;
      if (currentSegments.length === 0 && !currentSummary) return;

      cancelAutoPersist();

      const createdAt = overrides?.createdAt ?? sessionCreatedAtRef.current;
      const effectiveCustomTitle = (
        overrides?.customTitle ?? customTitleRef.current
      ).trim();
      const effectiveCostUsd =
        overrides?.estimatedCostUsd !== undefined
          ? overrides.estimatedCostUsd
          : sessionCostUsdRef.current > 0
          ? sessionCostUsdRef.current
          : undefined;
      const record: RecordingSessionRecord = {
        id: overrides?.id ?? sessionIdRef.current,
        title:
          overrides?.title ??
          (effectiveCustomTitle ||
            deriveSessionTitle(currentSegments, currentSummary, createdAt)),
        ...(effectiveCustomTitle ? { customTitle: effectiveCustomTitle } : {}),
        createdAt,
        durationMs: overrides?.durationMs ?? elapsedMsRef.current,
        inputLanguage:
          overrides?.inputLanguage ?? sessionInputLanguageRef.current,
        transcriptionMode:
          overrides?.transcriptionMode ?? sessionModeRef.current,
        targetLanguage:
          overrides?.targetLanguage ?? sessionTargetLanguageRef.current,
        segments: [...currentSegments],
        summaryMarkdown: currentSummary,
        chatMessages: [...(overrides?.chatMessages ?? chatMessagesRef.current)],
        latencyMetrics:
          overrides?.latencyMetrics ?? latencyMetricsRef.current,
        ...(effectiveCostUsd !== undefined && effectiveCostUsd > 0
          ? { estimatedCostUsd: effectiveCostUsd }
          : {}),
      };

      try {
        await saveSessionRecord(record);
        setHistoryRecords((prev) => {
          const exists = prev.some((r) => r.id === record.id);
          const next = exists
            ? prev.map((r) => (r.id === record.id ? record : r))
            : [record, ...prev];
          return next.sort((a, b) => b.createdAt - a.createdAt);
        });
      } catch {
        // Ignore IndexedDB unavailability / quota errors so recording flow never crashes
      }
    },
    [cancelAutoPersist]
  );

  const scheduleAutoPersist = useCallback(
    (delayMs = 800) => {
      if (isDemoSessionRef.current) return;
      const gen = sessionGenerationRef.current;
      cancelAutoPersist();
      autoPersistTimerRef.current = setTimeout(() => {
        autoPersistTimerRef.current = null;
        void persistCurrentRecord({ durationMs: getLiveElapsedMs() }, gen);
      }, delayMs);
    },
    [cancelAutoPersist, getLiveElapsedMs, persistCurrentRecord]
  );

  const formatRetryHint = useCallback((info: RetryEventInfo): string => {
    const secs = Math.max(1, Math.ceil(info.waitMs / 1000));
    return info.isRateLimited
      ? `API 速率限制 (429)，${secs} 秒後自動重試 (${info.attempt}/${info.maxAttempts})`
      : `連線重試中 (${info.attempt}/${info.maxAttempts})⋯`;
  }, []);

  const dispatchTranslationBatch = useCallback(
    (batch: TranscriptSegment[], options?: { force?: boolean }) => {
      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey || batch.length === 0) return;

      const eligible: TranscriptSegment[] = [];
      for (const candidate of batch) {
        const current =
          segmentsRef.current.find((s) => s.id === candidate.id) ?? candidate;
        if (inFlightTranslationIdsRef.current.has(current.id)) continue;
        if (!shouldTranslateSegment(current, options)) continue;
        eligible.push(current);
      }
      if (eligible.length === 0) return;

      const gen = sessionGenerationRef.current;
      const signal = sessionAbortRef.current.signal;
      const inputLang = sessionInputLanguageRef.current;
      const targetLang = sessionTargetLanguageRef.current;
      const customVocab = settingsRef.current.customVocabulary;

      for (const seg of eligible) {
        inFlightTranslationIdsRef.current.add(seg.id);
      }

      translationQueueRef.current?.enqueue(async () => {
        try {
          if (sessionGenerationRef.current !== gen || signal.aborted) return;

          const stillEligible: TranscriptSegment[] = [];
          for (const candidate of eligible) {
            const current =
              segmentsRef.current.find((s) => s.id === candidate.id) ?? candidate;
            if (!shouldTranslateSegment(current, options)) continue;
            stillEligible.push(current);
          }
          if (stillEligible.length === 0) return;

          const batchIdSet = new Set(stillEligible.map((s) => s.id));
          const firstIdx = segmentsRef.current.findIndex(
            (s) => s.id === stillEligible[0].id
          );
          const precedingSegments =
            firstIdx >= 0
              ? segmentsRef.current
                  .slice(0, firstIdx)
                  .filter((s) => !s.audioRetryPending)
                  .slice(-4)
              : segmentsRef.current
                  .filter((s) => !batchIdSet.has(s.id) && !s.audioRetryPending)
                  .slice(-4);
          const recentContext = precedingSegments.map((s) => s.verbatimText);
          const recentPairs: ContextPair[] = precedingSegments.map((s) => ({
            verbatim: s.verbatimText,
            translated:
              s.translationStatus === 'done' && s.translatedText
                ? s.translatedText
                : undefined,
          }));

          let jobApiCalls = 0;
          const outcomes = await translateSegmentBatch({
            apiKey,
            items: stillEligible.map((s) => ({
              id: s.id,
              verbatimText: s.verbatimText,
            })),
            inputLanguage: inputLang,
            targetLanguage: targetLang,
            customVocabulary: customVocab,
            recentContext,
            recentPairs,
            signal,
            onApiRequest: () => {
              jobApiCalls++;
              if (jobApiCalls > 1) {
                translationQueueRef.current?.recordExternalRequest();
              }
            },
            onRetry: (info) => {
              if (sessionGenerationRef.current !== gen || signal.aborted) return;
              if (info.isRateLimited) {
                translationQueueRef.current?.applyCooldown(info.waitMs);
              }
              const notice = formatRetryHint(info);
              setRateLimitNotice(notice);
              updateSegments((prev) => {
                let next = prev;
                for (const id of batchIdSet) {
                  next = patchSegmentById(
                    next,
                    id,
                    {
                      translationStatus: 'retrying',
                      retryInfo: notice,
                      translationError: undefined,
                    },
                    { allowOverwriteDone: Boolean(options?.force) }
                  );
                }
                return next;
              });
            },
          });
          if (sessionGenerationRef.current !== gen || signal.aborted) return;

          setRateLimitNotice((prev) =>
            prev.startsWith('API 速率限制') || prev.startsWith('連線重試中')
              ? ''
              : prev
          );
          updateSegments((prev) => {
            let next = prev;
            for (const seg of stillEligible) {
              const outcome = outcomes.get(seg.id);
              if (outcome?.translatedText) {
                next = patchSegmentById(
                  next,
                  seg.id,
                  {
                    translatedText: outcome.translatedText,
                    translationStatus: 'done',
                    translationError: undefined,
                    retryInfo: undefined,
                  },
                  { allowOverwriteDone: Boolean(options?.force) }
                );
              } else {
                next = patchSegmentById(
                  next,
                  seg.id,
                  {
                    translationStatus: 'error',
                    translationError: outcome?.error ?? '未能產出目標語言譯文',
                    retryInfo: undefined,
                  },
                  { allowOverwriteDone: Boolean(options?.force) }
                );
              }
            }
            return next;
          });
          scheduleAutoPersist(400);
        } catch (err) {
          if (sessionGenerationRef.current !== gen || signal.aborted) return;
          const hint = formatTranslationErrorHint(err);
          updateSegments((prev) => {
            let next = prev;
            for (const seg of eligible) {
              next = patchSegmentById(
                next,
                seg.id,
                {
                  translationStatus: 'error',
                  translationError: hint,
                  retryInfo: undefined,
                },
                { allowOverwriteDone: Boolean(options?.force) }
              );
            }
            return next;
          });
          scheduleAutoPersist(400);
        } finally {
          for (const seg of eligible) {
            inFlightTranslationIdsRef.current.delete(seg.id);
          }
        }
      });
    },
    [formatRetryHint, scheduleAutoPersist, updateSegments]
  );

  useEffect(() => {
    const isPaid = settings.apiRateTier === 'paid';
    translationBatcherRef.current = new TranslationBatchScheduler({
      debounceMs: isPaid ? 600 : 1200,
      maxWaitMs: isPaid ? 2500 : 4000,
      minSentenceFlushChars: isPaid ? 24 : 45,
      maxBatchChars: isPaid ? 320 : 360,
      maxBatchSize: isPaid ? 4 : 5,
      isQueueBusy: () => Boolean(translationQueueRef.current?.isBusyOrThrottled()),
      onDispatchBatch: (batch) => {
        dispatchTranslationBatch(batch);
      },
    });
    return () => {
      translationBatcherRef.current?.clear();
      translationBatcherRef.current = null;
    };
  }, [dispatchTranslationBatch, settings.apiRateTier]);

  const enqueueSegmentTranslation = useCallback(
    (seg: TranscriptSegment) => {
      if (!settingsRef.current.apiKey.trim()) return;
      if (!shouldTranslateSegment(seg)) return;
      if (translationBatcherRef.current) {
        translationBatcherRef.current.enqueue(seg);
      } else {
        dispatchTranslationBatch([seg]);
      }
    },
    [dispatchTranslationBatch]
  );

  const enqueueEcoUtterance = useCallback(
    (
      wavBase64: string,
      startOffsetMs: number,
      hasOverlapWithPrevious = false
    ) => {
      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) return;
      const gen = sessionGenerationRef.current;
      const signal = sessionAbortRef.current.signal;
      const inputLang = sessionInputLanguageRef.current;
      const targetLang = sessionTargetLanguageRef.current;
      const customVocab = settingsRef.current.customVocabulary;
      const seq = ++ecoSeqRef.current;

      setPendingEcoUtterances((n) => n + 1);
      ecoQueueRef.current?.enqueue(async () => {
        if (sessionGenerationRef.current !== gen || signal.aborted) return;
        try {
          const preceding = segmentsRef.current
            .filter(
              (s) =>
                !s.audioRetryPending &&
                (ecoMetaMapRef.current.get(s.id)?.seq ?? -1) < seq
            )
            .sort(
              (a, b) =>
                (ecoMetaMapRef.current.get(a.id)?.seq ?? 0) -
                (ecoMetaMapRef.current.get(b.id)?.seq ?? 0)
            );
          const immediatePrev = preceding.find(
            (s) => ecoMetaMapRef.current.get(s.id)?.seq === seq - 1
          );
          const recentSlice = preceding.slice(-4);
          const recentContext = recentSlice.map((s) => s.verbatimText);
          const recentPairs: ContextPair[] = recentSlice.map((s) => ({
            verbatim: s.verbatimText,
            translated:
              s.translationStatus === 'done' && s.translatedText
                ? s.translatedText
                : undefined,
          }));

          let jobApiCalls = 0;
          const result = await transcribeAndTranslateWavEco({
            apiKey,
            wavBase64,
            inputLanguage: inputLang,
            targetLanguage: targetLang,
            customVocabulary: customVocab,
            recentContext,
            recentPairs,
            overlapFromPrevious: Boolean(hasOverlapWithPrevious && immediatePrev),
            signal,
            onApiRequest: () => {
              jobApiCalls++;
              if (jobApiCalls > 1) {
                ecoQueueRef.current?.recordExternalRequest();
              }
            },
            onRetry: (info) => {
              if (sessionGenerationRef.current !== gen || signal.aborted) return;
              if (info.isRateLimited) {
                ecoQueueRef.current?.applyCooldown(info.waitMs);
              }
              setRateLimitNotice(formatRetryHint(info));
            },
          });
          if (sessionGenerationRef.current !== gen || signal.aborted) return;

          setRateLimitNotice((prev) =>
            prev.startsWith('API 速率限制') || prev.startsWith('連線重試中')
              ? ''
              : prev
          );

          let verbatimText = result.verbatimText;
          if (!verbatimText) return;
          audioCaptureRef.current?.disableFallbackBuffering();

          let translatedText = result.translatedText;
          if (hasOverlapWithPrevious) {
            const prevNow = segmentsRef.current.find(
              (s) =>
                !s.audioRetryPending &&
                ecoMetaMapRef.current.get(s.id)?.seq === seq - 1
            );
            if (prevNow) {
              verbatimText = trimBoundaryOverlap(prevNow.verbatimText, verbatimText);
              if (!verbatimText) return;
              if (translatedText && prevNow.translatedText) {
                translatedText = trimBoundaryOverlap(
                  prevNow.translatedText,
                  translatedText
                );
              }
            }
          }

          const hasValidTranslation =
            Boolean(result.translatedText) && !result.translationFailed;
          const needsTrimFallbackTranslation =
            hasValidTranslation && !translatedText;
          const newSegment: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: startOffsetMs,
            formattedTime: formatElapsedTimestamp(startOffsetMs),
            verbatimText,
            translatedText:
              hasValidTranslation && translatedText ? translatedText : '',
            translationStatus: needsTrimFallbackTranslation
              ? 'pending'
              : hasValidTranslation
              ? 'done'
              : 'error',
            ...(!hasValidTranslation
              ? { translationError: '未能產出目標語言譯文' }
              : {}),
            detectedLanguage: result.detectedLanguage,
          };
          ecoMetaMapRef.current.set(newSegment.id, { seq, hasOverlapWithPrevious });

          let nextSegNeedsRetranslation: TranscriptSegment | null = null;
          updateSegments((prev) => {
            let updated = upsertEcoSegmentSorted(
              prev,
              newSegment,
              (s) => ecoMetaMapRef.current.get(s.id)?.seq ?? s.timestampMs
            );

            const nextSeg = updated.find(
              (s) =>
                !s.audioRetryPending &&
                ecoMetaMapRef.current.get(s.id)?.seq === seq + 1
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
                failedEcoWavMapRef.current.delete(nextSeg.id);
                updated = updated.filter((s) => s.id !== nextSeg.id);
              } else {
                let nextTranslated = nextSeg.translatedText;
                let nextStatus = nextSeg.translationStatus;
                if (newSegment.translatedText && nextSeg.translatedText) {
                  const trimmedNextTrans = trimBoundaryOverlap(
                    newSegment.translatedText,
                    nextSeg.translatedText
                  );
                  if (!trimmedNextTrans) {
                    nextTranslated = '';
                    nextStatus = 'pending';
                    nextSegNeedsRetranslation = {
                      ...nextSeg,
                      verbatimText: trimmedNext,
                      translatedText: '',
                      translationStatus: 'pending',
                    };
                  } else {
                    nextTranslated = trimmedNextTrans;
                  }
                }
                if (
                  trimmedNext !== nextSeg.verbatimText ||
                  nextTranslated !== nextSeg.translatedText ||
                  nextStatus !== nextSeg.translationStatus
                ) {
                  updated = updated.map((s) =>
                    s.id === nextSeg.id
                      ? {
                          ...s,
                          verbatimText: trimmedNext,
                          translatedText: nextTranslated,
                          translationStatus: nextStatus,
                        }
                      : s
                  );
                }
              }
            }

            return updated;
          });
          scheduleAutoPersist(400);

          if (needsTrimFallbackTranslation) {
            enqueueSegmentTranslation(newSegment);
          }
          if (nextSegNeedsRetranslation) {
            enqueueSegmentTranslation(nextSegNeedsRetranslation);
          }
        } catch (err) {
          if (sessionGenerationRef.current !== gen || signal.aborted) return;
          const failedSeg: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: startOffsetMs,
            formattedTime: formatElapsedTimestamp(startOffsetMs),
            verbatimText: '（此段語音轉錄失敗，請點擊重試）',
            translatedText: '',
            translationStatus: 'error',
            audioRetryPending: true,
          };
          ecoMetaMapRef.current.set(failedSeg.id, { seq, hasOverlapWithPrevious });
          failedEcoWavMapRef.current.set(failedSeg.id, {
            wavBase64,
            startOffsetMs,
            hasOverlapWithPrevious,
            seq,
          });
          updateSegments((prev) =>
            upsertEcoSegmentSorted(
              prev,
              failedSeg,
              (s) => ecoMetaMapRef.current.get(s.id)?.seq ?? s.timestampMs
            )
          );
          scheduleAutoPersist(400);
          setErrorBanner(
            err instanceof Error
              ? `省額度語句轉譯失敗（可在逐字稿卡片點擊重新轉錄）：${err.message}`
              : '省額度語句轉譯失敗，請檢查網路並在卡片點擊重新轉錄。'
          );
        } finally {
          if (sessionGenerationRef.current === gen) {
            setPendingEcoUtterances((n) => Math.max(0, n - 1));
            if ((ecoQueueRef.current?.pendingCount ?? 0) <= 1) {
              setStatusNotice((prev) =>
                prev.startsWith('尚有尾段語音') ? '' : prev
              );
            }
          }
        }
      });
    },
    [enqueueSegmentTranslation, formatRetryHint, scheduleAutoPersist, updateSegments]
  );

  const resetSessionWorkspace = useCallback(() => {
    abortActiveAsyncWork();
    sessionGenerationRef.current += 1;
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }
    ecoSeqRef.current = 0;
    ecoMetaMapRef.current.clear();
    failedEcoWavMapRef.current.clear();
    retryingEcoIdsRef.current.clear();
    isDemoSessionRef.current = false;
    setIsDemoSession(false);

    const freshId = crypto.randomUUID();
    const now = Date.now();
    sessionIdRef.current = freshId;
    setSessionId(freshId);
    sessionCreatedAtRef.current = now;
    setSessionCreatedAt(now);

    const mode = settingsRef.current.transcriptionMode;
    const inLang = settingsRef.current.inputLanguage;
    const outLang = settingsRef.current.targetLanguage;
    sessionModeRef.current = mode;
    setSessionMode(mode);
    sessionInputLanguageRef.current = inLang;
    setSessionInputLanguage(inLang);
    sessionTargetLanguageRef.current = outLang;
    setSessionTargetLanguage(outLang);

    segmentsRef.current = [];
    setSegments([]);
    interimTextRef.current = '';
    setInterimText('');
    summaryMarkdownRef.current = '';
    setSummaryMarkdown('');
    isSummarizingRef.current = false;
    setIsSummarizing(false);
    chatMessagesRef.current = [];
    setChatMessages([]);
    isAskingQuestionRef.current = false;
    setIsAskingQuestion(false);
    elapsedMsRef.current = 0;
    accumulatedElapsedMsRef.current = 0;
    recordingStartAtRef.current = 0;
    lastRenderedSecRef.current = -1;
    setElapsedMs(0);
    lastRenderedRmsRef.current = 0;
    setAudioRms(0);
    customTitleRef.current = '';
    setCustomTitle('');
    setIsEditingTitle(false);
    setTitleDraft('');
    sessionCostUsdRef.current = 0;
    setSessionCostUsd(0);
    isImportingAudioRef.current = false;
    setIsImportingAudio(false);
    setIsWakeLockActive(false);
    setIsVadSpeaking(false);
    setVadSavedPercent(0);
    setPendingEcoUtterances(0);
    latencyMetricsRef.current = undefined;
    setLatencyMetrics(undefined);
    setFinalizingTickMs(0);
    setErrorBanner('');
    setStatusNotice('');
    setRateLimitNotice('');
    setActiveTab('transcript');
    phaseRef.current = 'IDLE';
    setPhase('IDLE');
  }, [abortActiveAsyncWork]);

  const handleCancelConnecting = useCallback(() => {
    if (phaseRef.current !== 'CONNECTING') return;
    sessionGenerationRef.current += 1;
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }
    const capture = audioCaptureRef.current;
    audioCaptureRef.current = null;
    void capture?.stop();
    const transcriber = transcriberRef.current;
    transcriberRef.current = null;
    transcriber?.close();
    ringBufferRef.current.clear();
    liveVadGateRef.current = null;
    ecoSegmenterRef.current = null;
    elapsedMsRef.current = 0;
    accumulatedElapsedMsRef.current = 0;
    recordingStartAtRef.current = 0;
    lastRenderedSecRef.current = -1;
    setElapsedMs(0);
    lastRenderedRmsRef.current = 0;
    setAudioRms(0);
    setIsWakeLockActive(false);
    setIsVadSpeaking(false);
    setVadSavedPercent(0);
    setStatusNotice('');
    phaseRef.current = 'IDLE';
    setPhase('IDLE');
  }, []);

  const handleStartRecording = useCallback(async () => {
    if (
      phaseRef.current === 'CONNECTING' ||
      phaseRef.current === 'RECORDING' ||
      phaseRef.current === 'PAUSED' ||
      phaseRef.current === 'FINALIZING' ||
      isImportingAudioRef.current
    ) {
      return;
    }

    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) {
      setIsSettingsOpen(true);
      setErrorBanner('請先在設定中輸入你的 Gemini API Key 才能開始即時錄音。');
      return;
    }

    resetSessionWorkspace();
    const gen = sessionGenerationRef.current;
    const activeMode = settingsRef.current.transcriptionMode;
    const useVad = settingsRef.current.vadEnabled;
    const captureProfile = settingsRef.current.audioCaptureProfile ?? 'standard';
    recordingModeRef.current = activeMode;
    sessionModeRef.current = activeMode;
    setSessionMode(activeMode);

    phaseRef.current = 'CONNECTING';
    setPhase('CONNECTING');
    setErrorBanner('');

    // Keep recordingStartAtRef at 0 until mic capture actually starts so permission prompt time isn't counted
    accumulatedElapsedMsRef.current = 0;
    recordingStartAtRef.current = 0;
    const sessionStartWallMs = Date.now();
    sessionCreatedAtRef.current = sessionStartWallMs;
    setSessionCreatedAt(sessionStartWallMs);

    ringBufferRef.current.clear();
    liveVadGateRef.current = null;
    ecoSegmenterRef.current = null;

    const audioCapture = new MobileAudioCapture();
    audioCaptureRef.current = audioCapture;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    lastRenderedSecRef.current = -1;
    lastRenderedRmsRef.current = 0;
    timerIntervalRef.current = setInterval(() => {
      const ms = getLiveElapsedMs();
      elapsedMsRef.current = ms;
      const wholeSec = Math.floor(ms / 1000);
      if (wholeSec !== lastRenderedSecRef.current) {
        lastRenderedSecRef.current = wholeSec;
        setElapsedMs(ms);
      }
    }, 200);

    const handleAudioInterruption = (event: AudioInterruptionEvent) => {
      if (sessionGenerationRef.current !== gen) return;
      if (phaseRef.current === 'PAUSED') return;
      if (event.kind === 'interrupted') {
        setStatusNotice(event.message);
      } else if (event.kind === 'resumed') {
        setStatusNotice('');
        showToast('麥克風收音已恢復');
      } else if (event.kind === 'track-ended') {
        setStatusNotice('麥克風已中斷');
        setErrorBanner(event.message);
      }
    };

    // Branch 1: Quota-Saver ("超省額度") Mode — Local VAD sentence slicing + single-call Flash-Lite (~80% cheaper)
    if (activeMode === 'eco') {
      const ecoSegmenter = new EcoVadSegmenter({
        captureProfile,
        onUtteranceWav: ({ wavBase64, startOffsetMs, hasOverlapWithPrevious }) => {
          if (sessionGenerationRef.current !== gen) return;
          enqueueEcoUtterance(wavBase64, startOffsetMs, hasOverlapWithPrevious);
        },
        onActivityChange: (speaking, savedPct) => {
          if (sessionGenerationRef.current !== gen) return;
          setIsVadSpeaking(speaking);
          setVadSavedPercent(savedPct);
        },
      });
      ecoSegmenterRef.current = ecoSegmenter;

      try {
        await audioCapture.start(
          (chunk) => {
            if (sessionGenerationRef.current !== gen) return;
            if (phaseRef.current === 'PAUSED') return;
            if (recordingStartAtRef.current === 0) {
              recordingStartAtRef.current = Date.now();
            }
            updateAudioRmsThrottled(chunk.rms);
            const offsetMs = getLiveElapsedMs();
            ecoSegmenter.processChunk(chunk, offsetMs);
          },
          (locked) => {
            if (sessionGenerationRef.current !== gen) return;
            setIsWakeLockActive(locked);
          },
          { onInterruption: handleAudioInterruption, captureProfile }
        );
        if (sessionGenerationRef.current !== gen) {
          await audioCapture.stop();
          return;
        }
        if (recordingStartAtRef.current === 0) {
          recordingStartAtRef.current = Date.now();
        }
        phaseRef.current = 'RECORDING';
        setPhase('RECORDING');
      } catch (err) {
        await audioCapture.stop();
        if (sessionGenerationRef.current !== gen) return;
        if (timerIntervalRef.current) {
          clearInterval(timerIntervalRef.current);
          timerIntervalRef.current = null;
        }
        audioCaptureRef.current = null;
        ecoSegmenterRef.current = null;
        lastRenderedRmsRef.current = 0;
        setAudioRms(0);
        phaseRef.current = 'IDLE';
        setPhase('IDLE');
        setErrorBanner(
          err instanceof Error ? err.message : '啟動麥克風失敗，請確認錄音權限。'
        );
      }
      return;
    }

    // Branch 2: Ultra-Fast Verbatim ("極速逐字") Mode — Gemini Transcribe Live 1 WebSocket + Optional Local VAD Gate
    const customVocab = parseCustomVocabularyTerms(
      settingsRef.current.customVocabulary
    );

    const languageCodes = resolveBcp47LanguageCodes(
      sessionInputLanguageRef.current
    );

    const transcriber = new GeminiLiveTranscriber({
      apiKey,
      languageCodes,
      customVocabulary: customVocab,
      callbacks: {
        onSetupReady: () => {
          if (sessionGenerationRef.current !== gen) return;
          if (useVad) {
            const vadGate = new LiveVadStreamGate({
              captureProfile,
              onForwardChunk: (b64, rms) => transcriber.sendPcmChunk(b64, rms),
              onSilencePause: () => transcriber.notifySilencePause(),
              onGateStateChange: (speaking, savedPct) => {
                if (sessionGenerationRef.current !== gen) return;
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
          if (sessionGenerationRef.current !== gen) return;
          interimTextRef.current = text;
          setInterimText(text);
        },
        onFinalSegment: (verbatimText, languageCode, utteranceStartAtMs) => {
          if (sessionGenerationRef.current !== gen) return;
          const activeSegElapsed =
            recordingStartAtRef.current > 0
              ? Math.max(0, (utteranceStartAtMs ?? Date.now()) - recordingStartAtRef.current)
              : 0;
          const offsetMs = Math.max(
            0,
            accumulatedElapsedMsRef.current + activeSegElapsed
          );
          const newSegment: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: offsetMs,
            formattedTime: formatElapsedTimestamp(offsetMs),
            verbatimText,
            translatedText: '',
            translationStatus: 'pending',
            detectedLanguage: languageCode,
          };
          updateSegments((prev) => appendCommittedSegment(prev, newSegment));
          audioCaptureRef.current?.disableFallbackBuffering();
          logInterimCommit({
            source: 'app-append',
            chars: verbatimText.length,
            segmentId: newSegment.id,
            totalSegments: segmentsRef.current.length,
          });
          enqueueSegmentTranslation(newSegment);
          scheduleAutoPersist(800);
        },
        onStatusNotice: (notice) => {
          if (sessionGenerationRef.current !== gen) return;
          setStatusNotice(notice);
        },
        onReconnected: () => {
          if (sessionGenerationRef.current !== gen) return;
          setErrorBanner('');
        },
        onUsage: (delta) => {
          usageMonitor.recordUsage(delta);
        },
        onError: (err) => {
          if (sessionGenerationRef.current !== gen) return;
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
            if (sessionGenerationRef.current !== gen) return;
            if (phaseRef.current === 'PAUSED') return;
            if (recordingStartAtRef.current === 0) {
              recordingStartAtRef.current = Date.now();
            }
            updateAudioRmsThrottled(chunk.rms);
            ringBufferRef.current.push(chunk);
          },
          (locked) => {
            if (sessionGenerationRef.current !== gen) return;
            setIsWakeLockActive(locked);
          },
          { onInterruption: handleAudioInterruption, captureProfile }
        ),
        transcriber.connect(),
      ]);
      if (sessionGenerationRef.current !== gen) {
        await audioCapture.stop();
        transcriber.close();
        return;
      }
      if (recordingStartAtRef.current === 0) {
        recordingStartAtRef.current = Date.now();
      }
      phaseRef.current = 'RECORDING';
      setPhase('RECORDING');
    } catch (err) {
      await audioCapture.stop();
      transcriber.close();
      if (sessionGenerationRef.current !== gen) return;
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      audioCaptureRef.current = null;
      transcriberRef.current = null;
      liveVadGateRef.current = null;
      ringBufferRef.current.clear();
      lastRenderedRmsRef.current = 0;
      setAudioRms(0);
      phaseRef.current = 'IDLE';
      setPhase('IDLE');
      setErrorBanner(
        err instanceof Error ? err.message : '啟動麥克風或 Gemini 連線失敗。'
      );
    }
  }, [
    enqueueEcoUtterance,
    enqueueSegmentTranslation,
    getLiveElapsedMs,
    resetSessionWorkspace,
    scheduleAutoPersist,
    showToast,
    updateAudioRmsThrottled,
    updateSegments,
  ]);

  const handlePauseRecording = useCallback(() => {
    if (phaseRef.current !== 'RECORDING' || isDemoSessionRef.current) return;
    const accumulated = getLiveElapsedMs();
    accumulatedElapsedMsRef.current = accumulated;
    recordingStartAtRef.current = 0;
    elapsedMsRef.current = accumulated;
    lastRenderedSecRef.current = Math.floor(accumulated / 1000);
    setElapsedMs(accumulated);

    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    phaseRef.current = 'PAUSED';
    setPhase('PAUSED');
    lastRenderedRmsRef.current = 0;
    setAudioRms(0);
    setIsVadSpeaking(false);

    void audioCaptureRef.current?.pause();
    if (recordingModeRef.current === 'eco') {
      ecoSegmenterRef.current?.flushRemaining();
    } else {
      liveVadGateRef.current?.pause();
      transcriberRef.current?.pause();
    }
    scheduleAutoPersist(200);
  }, [getLiveElapsedMs, scheduleAutoPersist]);

  const handleResumeRecording = useCallback(async () => {
    if (phaseRef.current !== 'PAUSED' || isDemoSessionRef.current) return;
    const gen = sessionGenerationRef.current;

    try {
      if (recordingModeRef.current !== 'eco' && transcriberRef.current) {
        setStatusNotice('正在恢復錄音連線⋯');
        await transcriberRef.current.resume();
        if (sessionGenerationRef.current !== gen || phaseRef.current !== 'PAUSED') {
          setStatusNotice('');
          return;
        }
        setStatusNotice('');
      }
      await audioCaptureRef.current?.resume();
    } catch (err) {
      if (sessionGenerationRef.current !== gen) return;
      setStatusNotice('');
      setErrorBanner(
        err instanceof Error
          ? `恢復錄音失敗：${err.message}`
          : '恢復麥克風失敗，請確認錄音權限。'
      );
      return;
    }
    if (sessionGenerationRef.current !== gen || phaseRef.current !== 'PAUSED') {
      return;
    }

    recordingStartAtRef.current = Date.now();
    phaseRef.current = 'RECORDING';
    setPhase('RECORDING');

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    timerIntervalRef.current = setInterval(() => {
      const ms = getLiveElapsedMs();
      elapsedMsRef.current = ms;
      const wholeSec = Math.floor(ms / 1000);
      if (wholeSec !== lastRenderedSecRef.current) {
        lastRenderedSecRef.current = wholeSec;
        setElapsedMs(ms);
      }
    }, 200);
  }, [getLiveElapsedMs]);

  const handleStopRecording = useCallback(async () => {
    if (phaseRef.current !== 'RECORDING' && phaseRef.current !== 'PAUSED') return;
    const gen = sessionGenerationRef.current;

    if (isDemoSessionRef.current) {
      clearDemoTimers();
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      const finalDemoMs = getLiveElapsedMs();
      accumulatedElapsedMsRef.current = 0;
      recordingStartAtRef.current = 0;
      elapsedMsRef.current = finalDemoMs;
      setElapsedMs(finalDemoMs);
      interimTextRef.current = '';
      setInterimText('');
      lastRenderedRmsRef.current = 0;
      setAudioRms(0);
      setIsVadSpeaking(false);
      setPendingEcoUtterances(0);
      phaseRef.current = 'FINALIZING';
      setPhase('FINALIZING');
      setActiveTab('summary');
      isSummarizingRef.current = true;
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
- 本地 VAD 內建 **600ms 前置緩衝**，有人說話時逐字串流，安靜滿 1.4 秒自動暫停傳送音訊封包。
- 每句定稿當下即由 **Gemini 3.5 Flash-Lite** 背景同步整理為繁體中文，兼顧原音忠實度與閱讀流暢度。

### 🔍 專有名詞
- **16kHz 16-bit PCM**：Gemini Live API 最佳低延遲串流音訊規格。
- **VAD 靜音節省**：自動省下課堂與會議中 **25% ～ 45%** 的無效空錄 Token。`;

      const demoFinishTimer = setTimeout(() => {
        if (sessionGenerationRef.current !== gen) return;
        summaryMarkdownRef.current = demoSummary;
        setSummaryMarkdown(demoSummary);
        isSummarizingRef.current = false;
        setIsSummarizing(false);
        const metrics: LatencyMetrics = {
          stopToTranscriptMs: 180,
          stopToCompleteMs: 1120,
          vadSavedPercent: 42,
        };
        latencyMetricsRef.current = metrics;
        setLatencyMetrics(metrics);
        phaseRef.current = 'COMPLETED';
        setPhase('COMPLETED');
        showToast('示範預覽完成（不會寫入正式歷史紀錄）');
      }, 650);
      demoTimersRef.current.push(demoFinishTimer);
      return;
    }

    const tStop = performance.now();
    const finalDurationMs = getLiveElapsedMs();
    accumulatedElapsedMsRef.current = 0;
    recordingStartAtRef.current = 0;
    elapsedMsRef.current = finalDurationMs;
    setElapsedMs(finalDurationMs);

    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    phaseRef.current = 'FINALIZING';
    setPhase('FINALIZING');
    lastRenderedRmsRef.current = 0;
    setAudioRms(0);
    setIsVadSpeaking(false);
    isSummarizingRef.current = true;
    setIsSummarizing(true);
    setActiveTab('summary');

    const stopwatchTimer = setInterval(() => {
      setFinalizingTickMs(Math.round(performance.now() - tStop));
    }, 80);

    const activeMode = recordingModeRef.current;
    let capturedVadSavedPercent: number | undefined;

    const activeCapture = audioCaptureRef.current;
    try {
      await activeCapture?.stop();
      audioCaptureRef.current = null;
      ringBufferRef.current.clear();

      if (sessionGenerationRef.current !== gen) return;

      const apiKey = settingsRef.current.apiKey.trim();

      if (activeMode === 'eco') {
        if (ecoSegmenterRef.current) {
          ecoSegmenterRef.current.flushRemaining();
          capturedVadSavedPercent = ecoSegmenterRef.current.getSavedPercent();
          ecoSegmenterRef.current = null;
        }
        ecoQueueRef.current?.expediteIfSafe();
        await ecoQueueRef.current?.waitForIdle(20_000);
        if (sessionGenerationRef.current !== gen) return;
        const remainingEcoJobs = ecoQueueRef.current?.pendingCount ?? 0;
        if (remainingEcoJobs === 0) {
          setPendingEcoUtterances(0);
        } else {
          setStatusNotice('尚有尾段語音於背景轉譯中，完成後可點「重新總結」更新摘要');
        }

        if (segmentsRef.current.length === 0 && remainingEcoJobs === 0 && apiKey) {
          const fallbackWavBase64 = activeCapture?.exportFallbackWavBase64() ?? null;
          if (fallbackWavBase64) {
            const sessionSignal = sessionAbortRef.current.signal;
            try {
              const recovered = await transcribeAndTranslateWavEco({
                apiKey,
                wavBase64: fallbackWavBase64,
                inputLanguage: sessionInputLanguageRef.current,
                targetLanguage: sessionTargetLanguageRef.current,
                customVocabulary: settingsRef.current.customVocabulary,
                signal: sessionSignal,
                onApiRequest: () => {
                  translationQueueRef.current?.recordExternalRequest();
                  ecoQueueRef.current?.recordExternalRequest();
                },
              });
              if (sessionGenerationRef.current !== gen || sessionSignal.aborted) return;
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
                updateSegments((prev) => appendCommittedSegment(prev, recoveredSeg));
              }
            } catch (err) {
              if (sessionGenerationRef.current !== gen || sessionSignal.aborted) return;
              setErrorBanner(
                err instanceof Error
                  ? `短音訊補救轉譯失敗：${err.message}`
                  : '短音訊補救轉譯失敗，請檢查網路或 API Key。'
              );
            }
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
        interimTextRef.current = '';
        setInterimText('');
        if (sessionGenerationRef.current !== gen) return;

        // Safety net: if Live stream produced 0 segments on an ultra-short clip despite audible voice,
        // transcribe directly from the in-memory WAV buffer in ~1s so no speech is ever lost!
        if (segmentsRef.current.length === 0 && apiKey) {
          const fallbackWavBase64 = activeCapture?.exportFallbackWavBase64() ?? null;
          if (fallbackWavBase64) {
            const sessionSignal = sessionAbortRef.current.signal;
            try {
              const recoveredText = await transcribeWavFallbackFast({
                apiKey,
                wavBase64: fallbackWavBase64,
                inputLanguage: sessionInputLanguageRef.current,
                customVocabulary: settingsRef.current.customVocabulary,
                signal: sessionSignal,
                onApiRequest: () => {
                  translationQueueRef.current?.recordExternalRequest();
                  ecoQueueRef.current?.recordExternalRequest();
                },
              });
              if (sessionGenerationRef.current !== gen || sessionSignal.aborted) return;
              if (recoveredText) {
                const recoveredSeg: TranscriptSegment = {
                  id: crypto.randomUUID(),
                  timestampMs: 0,
                  formattedTime: '00:00',
                  verbatimText: recoveredText,
                  translatedText: '',
                  translationStatus: 'pending',
                };
                updateSegments((prev) => appendCommittedSegment(prev, recoveredSeg));
                enqueueSegmentTranslation(recoveredSeg);
              }
            } catch (err) {
              if (sessionGenerationRef.current !== gen || sessionSignal.aborted) return;
              setErrorBanner(
                err instanceof Error
                  ? `短音訊補救轉錄失敗：${err.message}`
                  : '短音訊補救轉錄失敗，請檢查網路或 API Key。'
              );
            }
          }
        }

        // Flush any debounced live segments into the sequential rate-limited queue
        translationBatcherRef.current?.flushNow('flush');
        translationQueueRef.current?.expediteIfSafe();
      }

      if (sessionGenerationRef.current !== gen) return;

      const stopToTranscriptMs = Math.round(performance.now() - tStop);
      const preSummaryMetrics: LatencyMetrics = {
        stopToTranscriptMs,
        ...(capturedVadSavedPercent !== undefined
          ? { vadSavedPercent: capturedVadSavedPercent }
          : {}),
      };
      latencyMetricsRef.current = preSummaryMetrics;
      setLatencyMetrics(preSummaryMetrics);

      // Phase A persistence: save transcript immediately before summary streaming so a summary failure never drops transcripts
      if (segmentsRef.current.length > 0) {
        await persistCurrentRecord(
          {
            durationMs: finalDurationMs,
            transcriptionMode: activeMode,
            segments: [...segmentsRef.current],
            summaryMarkdown: '',
            latencyMetrics: preSummaryMetrics,
          },
          gen
        );
      }
      if (sessionGenerationRef.current !== gen) return;

      // Phase B: settle tail translations and stream summary in parallel
      const summaryController = new AbortController();
      summaryAbortRef.current = summaryController;

      if (apiKey) {
        const failedSegs = segmentsRef.current.filter(
          (s) => s.translationStatus === 'error' && !s.audioRetryPending
        );
        if (failedSegs.length > 0 && failedSegs.length <= 5) {
          const failedIds = new Set(failedSegs.map((s) => s.id));
          updateSegments((prev) => {
            let next = prev;
            for (const id of failedIds) {
              next = patchSegmentById(
                next,
                id,
                {
                  translationStatus: 'pending',
                  translationError: undefined,
                  retryInfo: undefined,
                },
                { allowOverwriteDone: true }
              );
            }
            return next;
          });
          for (let i = 0; i < failedSegs.length; i += 3) {
            dispatchTranslationBatch(failedSegs.slice(i, i + 3), { force: true });
          }
          translationQueueRef.current?.expediteIfSafe();
        }
      }

      let finalSummary = '';
      let summaryError: unknown = null;

      await Promise.all([
        translationQueueRef.current?.waitForIdle(8_000) ?? Promise.resolve(),
        streamStructuredSummary({
          apiKey,
          segments: segmentsRef.current,
          targetLanguage: sessionTargetLanguageRef.current,
          customVocabulary: settingsRef.current.customVocabulary,
          signal: summaryController.signal,
          onApiRequest: () => {
            translationQueueRef.current?.recordExternalRequest();
            ecoQueueRef.current?.recordExternalRequest();
          },
          onChunk: (partial) => {
            if (
              sessionGenerationRef.current !== gen ||
              summaryController.signal.aborted
            ) {
              return;
            }
            summaryMarkdownRef.current = partial;
            setSummaryMarkdown(partial);
          },
        })
          .then((full) => {
            finalSummary = full;
          })
          .catch((err: unknown) => {
            summaryError = err;
          }),
      ]);

      if (summaryAbortRef.current === summaryController) {
        summaryAbortRef.current = null;
      }

      if (
        sessionGenerationRef.current !== gen ||
        summaryController.signal.aborted
      ) {
        return;
      }

      if (summaryError) {
        const msg =
          summaryError instanceof Error
            ? summaryError.message
            : '產出總結時發生錯誤，請檢查網路或 API Key。';
        setErrorBanner(
          `總結產出失敗：${msg}（逐字稿已自動儲存，可點擊「重新產生總結」再試）`
        );
        phaseRef.current = 'COMPLETED';
        setPhase('COMPLETED');
        if (segmentsRef.current.length > 0) {
          await persistCurrentRecord(
            {
              durationMs: finalDurationMs,
              transcriptionMode: activeMode,
              segments: [...segmentsRef.current],
              summaryMarkdown: '',
              latencyMetrics: preSummaryMetrics,
            },
            gen
          );
        }
        return;
      }

      const stopToCompleteMs = Math.round(performance.now() - tStop);
      const metrics: LatencyMetrics = {
        stopToTranscriptMs,
        stopToCompleteMs,
        ...(capturedVadSavedPercent !== undefined
          ? { vadSavedPercent: capturedVadSavedPercent }
          : {}),
      };

      summaryMarkdownRef.current = finalSummary;
      setSummaryMarkdown(finalSummary);
      latencyMetricsRef.current = metrics;
      setLatencyMetrics(metrics);
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');

      await persistCurrentRecord(
        {
          durationMs: finalDurationMs,
          transcriptionMode: activeMode,
          segments: [...segmentsRef.current],
          summaryMarkdown: finalSummary,
          latencyMetrics: metrics,
        },
        gen
      );
    } catch (err) {
      if (sessionGenerationRef.current !== gen) return;
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');
      setErrorBanner(
        err instanceof Error ? err.message : '產出總結時發生錯誤，請檢查網路或 API Key。'
      );
      if (segmentsRef.current.length > 0) {
        await persistCurrentRecord(
          {
            durationMs: finalDurationMs,
            transcriptionMode: activeMode,
            segments: [...segmentsRef.current],
            summaryMarkdown: summaryMarkdownRef.current,
            latencyMetrics: latencyMetricsRef.current,
          },
          gen
        );
      }
    } finally {
      activeCapture?.clearFallbackBuffer();
      clearInterval(stopwatchTimer);
      if (sessionGenerationRef.current === gen) {
        isSummarizingRef.current = false;
        setIsSummarizing(false);
        if ((ecoQueueRef.current?.pendingCount ?? 0) === 0) {
          setPendingEcoUtterances(0);
        }
      }
    }
  }, [
    clearDemoTimers,
    dispatchTranslationBatch,
    enqueueSegmentTranslation,
    getLiveElapsedMs,
    persistCurrentRecord,
    showToast,
    updateSegments,
  ]);

  const handleRegenerateSummary = useCallback(async () => {
    if (
      segmentsRef.current.length === 0 ||
      isSummarizingRef.current ||
      phaseRef.current === 'CONNECTING' ||
      phaseRef.current === 'RECORDING' ||
      phaseRef.current === 'PAUSED' ||
      phaseRef.current === 'FINALIZING'
    ) {
      return;
    }

    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) {
      setIsSettingsOpen(true);
      setErrorBanner('請先設定 Gemini API Key 才能產生總結。');
      return;
    }

    const gen = sessionGenerationRef.current;
    if (summaryAbortRef.current) {
      summaryAbortRef.current.abort();
      summaryAbortRef.current = null;
    }
    const controller = new AbortController();
    summaryAbortRef.current = controller;

    setErrorBanner('');
    summaryMarkdownRef.current = '';
    setSummaryMarkdown('');
    isSummarizingRef.current = true;
    setIsSummarizing(true);

    try {
      const full = await streamStructuredSummary({
        apiKey,
        segments: segmentsRef.current,
        targetLanguage: sessionTargetLanguageRef.current,
        customVocabulary: settingsRef.current.customVocabulary,
        signal: controller.signal,
        onApiRequest: () => {
          translationQueueRef.current?.recordExternalRequest();
          ecoQueueRef.current?.recordExternalRequest();
        },
        onChunk: (partial) => {
          if (
            sessionGenerationRef.current !== gen ||
            controller.signal.aborted
          ) {
            return;
          }
          summaryMarkdownRef.current = partial;
          setSummaryMarkdown(partial);
        },
      });

      if (
        sessionGenerationRef.current !== gen ||
        controller.signal.aborted
      ) {
        return;
      }

      summaryMarkdownRef.current = full;
      setSummaryMarkdown(full);
      await persistCurrentRecord({ summaryMarkdown: full }, gen);
    } catch (err) {
      if (
        sessionGenerationRef.current !== gen ||
        controller.signal.aborted
      ) {
        return;
      }
      const msg =
        err instanceof Error ? err.message : '重新產出總結失敗，請稍後再試。';
      setErrorBanner(`總結產出失敗：${msg}`);
    } finally {
      if (summaryAbortRef.current === controller) {
        summaryAbortRef.current = null;
      }
      if (sessionGenerationRef.current === gen && !controller.signal.aborted) {
        isSummarizingRef.current = false;
        setIsSummarizing(false);
      }
    }
  }, [persistCurrentRecord]);

  const handleCancelSummary = useCallback(() => {
    const gen = sessionGenerationRef.current;
    if (summaryAbortRef.current) {
      summaryAbortRef.current.abort();
      summaryAbortRef.current = null;
    }
    isSummarizingRef.current = false;
    setIsSummarizing(false);
    if (phaseRef.current === 'FINALIZING') {
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');
      void persistCurrentRecord({ summaryMarkdown: summaryMarkdownRef.current }, gen);
    }
    showToast('已取消總結產出');
  }, [persistCurrentRecord, showToast]);

  const handleCancelImport = useCallback(() => {
    sessionGenerationRef.current += 1;
    const nextGen = sessionGenerationRef.current;
    abortActiveAsyncWork();
    isImportingAudioRef.current = false;
    setIsImportingAudio(false);
    isSummarizingRef.current = false;
    setIsSummarizing(false);
    setStatusNotice('');
    const hasPartialSegments = segmentsRef.current.length > 0;
    const nextPhase: RecorderPhase = hasPartialSegments ? 'COMPLETED' : 'IDLE';
    phaseRef.current = nextPhase;
    setPhase(nextPhase);
    if (hasPartialSegments) {
      void persistCurrentRecord(
        {
          durationMs: elapsedMsRef.current,
          segments: [...segmentsRef.current],
          summaryMarkdown: summaryMarkdownRef.current,
        },
        nextGen
      );
    }
    showToast('已取消匯入轉錄');
  }, [abortActiveAsyncWork, persistCurrentRecord, showToast]);

  const handleImportAudioFile = useCallback(
    async (file: File) => {
      if (
        phaseRef.current === 'CONNECTING' ||
        phaseRef.current === 'RECORDING' ||
        phaseRef.current === 'PAUSED' ||
        phaseRef.current === 'FINALIZING' ||
        isImportingAudioRef.current
      ) {
        return;
      }

      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) {
        setIsSettingsOpen(true);
        setErrorBanner('請先在設定中輸入你的 Gemini API Key 才能匯入音檔轉錄。');
        return;
      }

      resetSessionWorkspace();
      // Imported audio always runs batch transcribe + translation, never Eco mode
      sessionModeRef.current = 'live';
      setSessionMode('live');
      const gen = sessionGenerationRef.current;
      const baseTitle = file.name.replace(/\.[^/.]+$/, '').trim().slice(0, 60);
      if (baseTitle) {
        customTitleRef.current = baseTitle;
        setCustomTitle(baseTitle);
      }

      isImportingAudioRef.current = true;
      setIsImportingAudio(true);
      phaseRef.current = 'FINALIZING';
      setPhase('FINALIZING');
      setStatusNotice('正在解碼與切分音檔⋯');
      setErrorBanner('');
      setActiveTab('transcript');

      const tStart = performance.now();
      const signal = sessionAbortRef.current.signal;
      let summaryController: AbortController | null = null;

      try {
        const { chunks, durationMs } = await prepareAudioFileForTranscription(file);
        if (sessionGenerationRef.current !== gen || signal.aborted) return;

        if (durationMs > 0) {
          elapsedMsRef.current = durationMs;
          lastRenderedSecRef.current = Math.floor(durationMs / 1000);
          setElapsedMs(durationMs);
        }

        const isPaidTier = settingsRef.current.apiRateTier === 'paid';
        const pendingBatch: TranscriptSegment[] = [];
        const flushBatch = () => {
          if (pendingBatch.length === 0) return;
          const batch = pendingBatch.splice(0, pendingBatch.length);
          dispatchTranslationBatch(batch);
        };

        for (let idx = 0; idx < chunks.length; idx++) {
          if (sessionGenerationRef.current !== gen || signal.aborted) return;
          const chunk = chunks[idx];
          setStatusNotice(`轉錄音檔 ${idx + 1}/${chunks.length}⋯`);

          const verbatimText = await transcribeWavFallbackFast({
            apiKey,
            wavBase64: chunk.wavBase64,
            mimeType: chunk.mimeType,
            inputLanguage: sessionInputLanguageRef.current,
            customVocabulary: settingsRef.current.customVocabulary,
            signal,
            onApiRequest: () => {
              translationQueueRef.current?.recordExternalRequest();
              ecoQueueRef.current?.recordExternalRequest();
            },
            onRetry: (info) => {
              if (sessionGenerationRef.current !== gen || signal.aborted) return;
              if (info.isRateLimited) {
                translationQueueRef.current?.applyCooldown(info.waitMs);
              }
              setRateLimitNotice(formatRetryHint(info));
            },
          });
          if (sessionGenerationRef.current !== gen || signal.aborted) return;

          setRateLimitNotice((prev) =>
            prev.startsWith('API 速率限制') || prev.startsWith('連線重試中')
              ? ''
              : prev
          );

          const trimmed = verbatimText.trim();
          if (!trimmed) continue;

          const seg: TranscriptSegment = {
            id: crypto.randomUUID(),
            timestampMs: chunk.startOffsetMs,
            formattedTime: formatElapsedTimestamp(chunk.startOffsetMs),
            verbatimText: trimmed,
            translatedText: '',
            translationStatus: 'pending',
          };
          updateSegments((prev) => appendCommittedSegment(prev, seg));
          if (shouldTranslateSegment(seg)) {
            pendingBatch.push(seg);
            if (isPaidTier && pendingBatch.length >= 3) {
              flushBatch();
            }
          }
        }

        if (isPaidTier) {
          flushBatch();
        } else {
          for (let i = 0; i < pendingBatch.length; i += 3) {
            dispatchTranslationBatch(pendingBatch.slice(i, i + 3));
          }
          pendingBatch.length = 0;
        }
        if (sessionGenerationRef.current !== gen || signal.aborted) return;

        if (segmentsRef.current.length === 0) {
          setStatusNotice('');
          setErrorBanner('未從音檔偵測到可辨識的語音內容。');
          phaseRef.current = 'IDLE';
          setPhase('IDLE');
          return;
        }

        setStatusNotice('等待翻譯完成並產出摘要⋯');
        translationQueueRef.current?.expediteIfSafe();
        const waitBudgetMs = Math.min(
          90_000,
          Math.max(20_000, (translationQueueRef.current?.pendingCount ?? 0) * 12_000)
        );
        await (translationQueueRef.current?.waitForIdle(waitBudgetMs) ?? Promise.resolve());
        if (sessionGenerationRef.current !== gen || signal.aborted) return;

        const stopToTranscriptMs = Math.round(performance.now() - tStart);
        const preSummaryMetrics: LatencyMetrics = { stopToTranscriptMs };
        latencyMetricsRef.current = preSummaryMetrics;
        setLatencyMetrics(preSummaryMetrics);

        // Phase A persistence: ensure imported transcript is saved before summary streaming
        await persistCurrentRecord(
          {
            durationMs: elapsedMsRef.current,
            segments: [...segmentsRef.current],
            summaryMarkdown: '',
            latencyMetrics: preSummaryMetrics,
          },
          gen
        );
        if (sessionGenerationRef.current !== gen || signal.aborted) return;

        setStatusNotice('正在串流產出重點總結⋯');
        setActiveTab('summary');
        isSummarizingRef.current = true;
        setIsSummarizing(true);

        summaryController = new AbortController();
        summaryAbortRef.current = summaryController;

        const fullSummary = await streamStructuredSummary({
          apiKey,
          segments: segmentsRef.current,
          targetLanguage: sessionTargetLanguageRef.current,
          customVocabulary: settingsRef.current.customVocabulary,
          signal: summaryController.signal,
          onApiRequest: () => {
            translationQueueRef.current?.recordExternalRequest();
            ecoQueueRef.current?.recordExternalRequest();
          },
          onChunk: (partial) => {
            if (
              sessionGenerationRef.current !== gen ||
              summaryController?.signal.aborted
            ) {
              return;
            }
            summaryMarkdownRef.current = partial;
            setSummaryMarkdown(partial);
          },
        });

        if (
          sessionGenerationRef.current !== gen ||
          summaryController.signal.aborted
        ) {
          return;
        }

        const metrics: LatencyMetrics = {
          stopToTranscriptMs,
          stopToCompleteMs: Math.round(performance.now() - tStart),
        };
        summaryMarkdownRef.current = fullSummary;
        setSummaryMarkdown(fullSummary);
        latencyMetricsRef.current = metrics;
        setLatencyMetrics(metrics);
        phaseRef.current = 'COMPLETED';
        setPhase('COMPLETED');

        await persistCurrentRecord(
          {
            durationMs: elapsedMsRef.current,
            segments: [...segmentsRef.current],
            summaryMarkdown: fullSummary,
            latencyMetrics: metrics,
          },
          gen
        );
        showToast('音檔轉錄與摘要完成');
      } catch (err) {
        if (
          (err instanceof DOMException && err.name === 'AbortError') ||
          (err instanceof Error && err.name === 'AbortError') ||
          sessionGenerationRef.current !== gen ||
          signal.aborted
        ) {
          return;
        }
        const msg =
          err instanceof Error ? err.message : '匯入音檔轉錄時發生錯誤。';
        setErrorBanner(`音檔轉錄失敗：${msg}`);
        const nextPhase: RecorderPhase =
          segmentsRef.current.length > 0 ? 'COMPLETED' : 'IDLE';
        phaseRef.current = nextPhase;
        setPhase(nextPhase);
        if (segmentsRef.current.length > 0) {
          await persistCurrentRecord(
            {
              durationMs: elapsedMsRef.current,
              segments: [...segmentsRef.current],
              summaryMarkdown: summaryMarkdownRef.current,
              latencyMetrics: latencyMetricsRef.current,
            },
            gen
          );
        }
      } finally {
        if (summaryController && summaryAbortRef.current === summaryController) {
          summaryAbortRef.current = null;
        }
        if (sessionGenerationRef.current === gen) {
          isImportingAudioRef.current = false;
          setIsImportingAudio(false);
          isSummarizingRef.current = false;
          setIsSummarizing(false);
          setStatusNotice('');
        }
      }
    },
    [
      dispatchTranslationBatch,
      formatRetryHint,
      persistCurrentRecord,
      resetSessionWorkspace,
      showToast,
      updateSegments,
    ]
  );

  const handleRunInteractiveDemo = useCallback(() => {
    resetSessionWorkspace();
    const gen = sessionGenerationRef.current;
    const demoMode = settingsRef.current.transcriptionMode;
    recordingModeRef.current = demoMode;
    sessionModeRef.current = demoMode;
    setSessionMode(demoMode);
    isDemoSessionRef.current = true;
    setIsDemoSession(true);
    phaseRef.current = 'RECORDING';
    setPhase('RECORDING');
    setIsVadSpeaking(true);
    accumulatedElapsedMsRef.current = 0;
    const startedAt = Date.now();
    recordingStartAtRef.current = startedAt;

    if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
    lastRenderedSecRef.current = -1;
    lastRenderedRmsRef.current = 0;
    timerIntervalRef.current = setInterval(() => {
      const ms = getLiveElapsedMs();
      elapsedMsRef.current = ms;
      const wholeSec = Math.floor(ms / 1000);
      if (wholeSec !== lastRenderedSecRef.current) {
        lastRenderedSecRef.current = wholeSec;
        setElapsedMs(ms);
      }
      updateAudioRmsThrottled(0.22 + Math.random() * 0.52);
    }, 150);

    if (demoMode === 'eco') {
      const t1 = setTimeout(() => {
        if (sessionGenerationRef.current !== gen) return;
        setIsVadSpeaking(false);
        setVadSavedPercent(31);
        setPendingEcoUtterances(1);
      }, 1150);

      const t2 = setTimeout(() => {
        if (sessionGenerationRef.current !== gen) return;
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
        if (sessionGenerationRef.current !== gen) return;
        setIsVadSpeaking(true);
      }, 2250);

      const t4 = setTimeout(() => {
        if (sessionGenerationRef.current !== gen) return;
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
      if (sessionGenerationRef.current !== gen) return;
      setInterimText('Okay team, let us review the mobile latency target...');
    }, 300);

    const t2 = setTimeout(() => {
      if (sessionGenerationRef.current !== gen) return;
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
        if (sessionGenerationRef.current !== gen) return;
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
      if (sessionGenerationRef.current !== gen) return;
      setIsVadSpeaking(true);
      setInterimText('所以我們用 Transcribe Live 1 搭配本地 VAD 靜音省流...');
    }, 2100);

    const t4 = setTimeout(() => {
      if (sessionGenerationRef.current !== gen) return;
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
  }, [getLiveElapsedMs, resetSessionWorkspace, updateAudioRmsThrottled]);

  const handleRetryTranslation = useCallback(
    (segmentId: string) => {
      const apiKey = settingsRef.current.apiKey.trim();
      if (!apiKey) {
        setIsSettingsOpen(true);
        setErrorBanner('請先設定 Gemini API Key 才能重新翻譯。');
        return;
      }
      const target = segmentsRef.current.find((s) => s.id === segmentId);
      if (!target) return;

      if (target.audioRetryPending) {
        const failedEco = failedEcoWavMapRef.current.get(segmentId);
        if (!failedEco) {
          setErrorBanner('原始音訊已釋放（僅限當次錄音工作階段保留），無法重新轉錄。');
          return;
        }
        if (retryingEcoIdsRef.current.has(segmentId)) return;
        retryingEcoIdsRef.current.add(segmentId);

        const gen = sessionGenerationRef.current;
        const signal = sessionAbortRef.current.signal;
        const inputLang = sessionInputLanguageRef.current;
        const targetLang = sessionTargetLanguageRef.current;
        const customVocab = settingsRef.current.customVocabulary;

        updateSegments((prev) =>
          prev.map((s) =>
            s.id === segmentId
              ? {
                  ...s,
                  verbatimText: '（重新轉錄語音中⋯）',
                  translatedText: '',
                  translationStatus: 'pending',
                  retryInfo: undefined,
                  audioRetryPending: false,
                }
              : s
          )
        );
        setPendingEcoUtterances((n) => n + 1);

        ecoQueueRef.current?.enqueue(async () => {
          try {
            if (sessionGenerationRef.current !== gen || signal.aborted) return;
            const preceding = segmentsRef.current
              .filter(
                (s) =>
                  s.id !== segmentId &&
                  !s.audioRetryPending &&
                  (ecoMetaMapRef.current.get(s.id)?.seq ?? -1) < failedEco.seq
              )
              .sort(
                (a, b) =>
                  (ecoMetaMapRef.current.get(a.id)?.seq ?? 0) -
                  (ecoMetaMapRef.current.get(b.id)?.seq ?? 0)
              );
            const immediatePrev = preceding.find(
              (s) => ecoMetaMapRef.current.get(s.id)?.seq === failedEco.seq - 1
            );
            const recentSlice = preceding.slice(-4);
            const recentContext = recentSlice.map((s) => s.verbatimText);
            const recentPairs: ContextPair[] = recentSlice.map((s) => ({
              verbatim: s.verbatimText,
              translated:
                s.translationStatus === 'done' && s.translatedText
                  ? s.translatedText
                  : undefined,
            }));

            let jobApiCalls = 0;
            const result = await transcribeAndTranslateWavEco({
              apiKey,
              wavBase64: failedEco.wavBase64,
              inputLanguage: inputLang,
              targetLanguage: targetLang,
              customVocabulary: customVocab,
              recentContext,
              recentPairs,
              overlapFromPrevious: Boolean(
                failedEco.hasOverlapWithPrevious && immediatePrev
              ),
              signal,
              onApiRequest: () => {
                jobApiCalls++;
                if (jobApiCalls > 1) {
                  ecoQueueRef.current?.recordExternalRequest();
                }
              },
              onRetry: (info) => {
                if (sessionGenerationRef.current !== gen || signal.aborted) return;
                if (info.isRateLimited) {
                  ecoQueueRef.current?.applyCooldown(info.waitMs);
                }
                const notice = formatRetryHint(info);
                setRateLimitNotice(notice);
                updateSegments((prev) =>
                  patchSegmentById(
                    prev,
                    segmentId,
                    {
                      translationStatus: 'retrying',
                      retryInfo: notice,
                      translationError: undefined,
                    },
                    { allowOverwriteDone: true }
                  )
                );
              },
            });
            if (sessionGenerationRef.current !== gen || signal.aborted) return;

            setRateLimitNotice((prev) =>
              prev.startsWith('API 速率限制') || prev.startsWith('連線重試中')
                ? ''
                : prev
            );

            failedEcoWavMapRef.current.delete(segmentId);
            let verbatimText = result.verbatimText;
            let translatedText = result.translatedText;

            if (verbatimText && failedEco.hasOverlapWithPrevious) {
              const prevNow = segmentsRef.current.find(
                (s) =>
                  !s.audioRetryPending &&
                  ecoMetaMapRef.current.get(s.id)?.seq === failedEco.seq - 1
              );
              if (prevNow) {
                verbatimText = trimBoundaryOverlap(prevNow.verbatimText, verbatimText);
                if (translatedText && prevNow.translatedText) {
                  translatedText = trimBoundaryOverlap(
                    prevNow.translatedText,
                    translatedText
                  );
                }
              }
            }

            if (!verbatimText) {
              ecoMetaMapRef.current.delete(segmentId);
              updateSegments((prev) => prev.filter((s) => s.id !== segmentId));
              scheduleAutoPersist(400);
              return;
            }

            const hasValidTranslation =
              Boolean(result.translatedText) && !result.translationFailed;
            const needsTrimFallbackTranslation =
              hasValidTranslation && !translatedText;
            const resolvedSegment: TranscriptSegment = {
              id: segmentId,
              timestampMs: failedEco.startOffsetMs,
              formattedTime: formatElapsedTimestamp(failedEco.startOffsetMs),
              verbatimText,
              translatedText:
                hasValidTranslation && translatedText ? translatedText : '',
              translationStatus: needsTrimFallbackTranslation
                ? 'pending'
                : hasValidTranslation
                ? 'done'
                : 'error',
              detectedLanguage: result.detectedLanguage,
            };

            updateSegments((prev) =>
              prev.map((s) => (s.id === segmentId ? resolvedSegment : s))
            );
            scheduleAutoPersist(400);
            if (needsTrimFallbackTranslation) {
              dispatchTranslationBatch([resolvedSegment], { force: true });
            }
          } catch (err) {
            if (sessionGenerationRef.current !== gen || signal.aborted) return;
            updateSegments((prev) =>
              prev.map((s) =>
                s.id === segmentId
                  ? {
                      ...s,
                      verbatimText: '（此段語音轉錄失敗，請點擊重試）',
                      translatedText: '',
                      translationStatus: 'error',
                      retryInfo: undefined,
                      audioRetryPending: true,
                    }
                  : s
              )
            );
            scheduleAutoPersist(400);
            setErrorBanner(
              err instanceof Error
                ? `重新轉錄失敗：${err.message}`
                : '重新轉錄失敗，請稍後再試。'
            );
          } finally {
            retryingEcoIdsRef.current.delete(segmentId);
            if (sessionGenerationRef.current === gen) {
              setPendingEcoUtterances((n) => Math.max(0, n - 1));
            }
          }
        });
        return;
      }

      updateSegments((prev) =>
        patchSegmentById(
          prev,
          segmentId,
          {
            translationStatus: 'pending',
            translationError: undefined,
            retryInfo: undefined,
          },
          { allowOverwriteDone: true }
        )
      );
      dispatchTranslationBatch([target], { force: true });
    },
    [dispatchTranslationBatch, formatRetryHint, scheduleAutoPersist, updateSegments]
  );

  const handleRetryAllFailedTranslations = useCallback(() => {
    const apiKey = settingsRef.current.apiKey.trim();
    if (!apiKey) {
      setIsSettingsOpen(true);
      setErrorBanner('請先設定 Gemini API Key 才能重試失敗項目。');
      return;
    }
    const failed = segmentsRef.current.filter(
      (s) => s.translationStatus === 'error'
    );
    if (failed.length === 0) return;

    const failedAudio = failed.filter((s) => s.audioRetryPending);
    const failedText = failed.filter((s) => !s.audioRetryPending);

    if (failedText.length > 0) {
      const failedTextIds = new Set(failedText.map((s) => s.id));
      updateSegments((prev) => {
        let next = prev;
        for (const id of failedTextIds) {
          next = patchSegmentById(
            next,
            id,
            {
              translationStatus: 'pending',
              translationError: undefined,
              retryInfo: undefined,
            },
            { allowOverwriteDone: true }
          );
        }
        return next;
      });
      for (let i = 0; i < failedText.length; i += 3) {
        dispatchTranslationBatch(failedText.slice(i, i + 3), { force: true });
      }
    }

    for (const seg of failedAudio) {
      handleRetryTranslation(seg.id);
    }
  }, [dispatchTranslationBatch, handleRetryTranslation, updateSegments]);

  const handleAskQuestion = useCallback(
    async (question: string) => {
      const isDemo = isDemoSessionRef.current;
      const apiKey = settingsRef.current.apiKey.trim();
      if (!isDemo && !apiKey) {
        setIsSettingsOpen(true);
        setErrorBanner('請先設定 Gemini API Key 才能使用 AI 追問。');
        return;
      }

      const gen = sessionGenerationRef.current;
      const baseHistory = chatMessagesRef.current;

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

      const updatedHistory = [...baseHistory, userMsg, placeholderMsg];
      chatMessagesRef.current = updatedHistory;
      setChatMessages(updatedHistory);
      isAskingQuestionRef.current = true;
      setIsAskingQuestion(true);

      if (isDemo && !apiKey) {
        const demoChatTimer = setTimeout(() => {
          if (sessionGenerationRef.current !== gen) return;
          const demoReply =
            '根據錄音內容，系統透過**本地 VAD 靜音過濾**消除空錄消耗，並支援切換「極速逐字」與「超省額度（省 ~80%）」雙模式，按下停止皆於 **5 秒內**完成總結。';
          const finalChat = [
            ...baseHistory,
            userMsg,
            { ...placeholderMsg, content: demoReply },
          ];
          chatMessagesRef.current = finalChat;
          setChatMessages(finalChat);
          isAskingQuestionRef.current = false;
          setIsAskingQuestion(false);
        }, 480);
        demoTimersRef.current.push(demoChatTimer);
        return;
      }

      if (qaAbortRef.current) {
        qaAbortRef.current.abort();
        qaAbortRef.current = null;
      }
      const controller = new AbortController();
      qaAbortRef.current = controller;

      try {
        const answer = await streamFollowUpAnswer({
          apiKey,
          segments: segmentsRef.current,
          summaryMarkdown: summaryMarkdownRef.current,
          chatHistory: baseHistory,
          question,
          targetLanguage: sessionTargetLanguageRef.current,
          customVocabulary: settingsRef.current.customVocabulary,
          signal: controller.signal,
          onApiRequest: () => {
            translationQueueRef.current?.recordExternalRequest();
            ecoQueueRef.current?.recordExternalRequest();
          },
          onChunk: (partial) => {
            if (
              sessionGenerationRef.current !== gen ||
              controller.signal.aborted
            ) {
              return;
            }
            const nextChat = chatMessagesRef.current.map((m) =>
              m.id === assistantId ? { ...m, content: partial } : m
            );
            chatMessagesRef.current = nextChat;
            setChatMessages(nextChat);
          },
        });

        if (
          sessionGenerationRef.current !== gen ||
          controller.signal.aborted
        ) {
          return;
        }

        const finalChat = [
          ...baseHistory,
          userMsg,
          { ...placeholderMsg, content: answer },
        ];
        chatMessagesRef.current = finalChat;
        setChatMessages(finalChat);
        await persistCurrentRecord({ chatMessages: finalChat }, gen);
      } catch (err) {
        if (
          sessionGenerationRef.current !== gen ||
          controller.signal.aborted
        ) {
          return;
        }
        const errText =
          err instanceof Error ? `追問失敗：${err.message}` : '追問失敗，請稍後再試。';
        const errChat = chatMessagesRef.current.map((m) =>
          m.id === assistantId ? { ...m, content: errText, isError: true } : m
        );
        chatMessagesRef.current = errChat;
        setChatMessages(errChat);
      } finally {
        if (qaAbortRef.current === controller) {
          qaAbortRef.current = null;
        }
        if (sessionGenerationRef.current === gen && !controller.signal.aborted) {
          isAskingQuestionRef.current = false;
          setIsAskingQuestion(false);
        }
      }
    },
    [persistCurrentRecord]
  );

  const handleCancelQuestion = useCallback(() => {
    const gen = sessionGenerationRef.current;
    if (qaAbortRef.current) {
      qaAbortRef.current.abort();
      qaAbortRef.current = null;
    }
    isAskingQuestionRef.current = false;
    setIsAskingQuestion(false);

    const current = chatMessagesRef.current;
    const last = current[current.length - 1];
    if (last && last.role === 'assistant') {
      if (!last.content.trim()) {
        const trimmed = current.slice(0, -1);
        chatMessagesRef.current = trimmed;
        setChatMessages(trimmed);
      } else {
        void persistCurrentRecord({ chatMessages: current }, gen);
      }
    }
    showToast('已中止追問回覆');
  }, [persistCurrentRecord, showToast]);

  const buildActiveRecordObject = useCallback((): RecordingSessionRecord => {
    const trimmedCustomTitle = customTitle.trim();
    return {
      id: sessionId,
      title:
        trimmedCustomTitle ||
        deriveSessionTitle(segmentsRef.current, summaryMarkdown, sessionCreatedAt),
      ...(trimmedCustomTitle ? { customTitle: trimmedCustomTitle } : {}),
      createdAt: sessionCreatedAt,
      durationMs: elapsedMs,
      inputLanguage: sessionInputLanguage,
      transcriptionMode: sessionMode,
      targetLanguage: sessionTargetLanguage,
      segments: segmentsRef.current,
      summaryMarkdown,
      chatMessages,
      latencyMetrics,
      ...(sessionCostUsd > 0 ? { estimatedCostUsd: sessionCostUsd } : {}),
    };
  }, [
    chatMessages,
    customTitle,
    elapsedMs,
    latencyMetrics,
    sessionCostUsd,
    sessionCreatedAt,
    sessionId,
    sessionInputLanguage,
    sessionMode,
    sessionTargetLanguage,
    summaryMarkdown,
  ]);

  const handleSaveSessionTitle = useCallback(() => {
    const trimmed = titleDraft.trim().slice(0, 60);
    customTitleRef.current = trimmed;
    setCustomTitle(trimmed);
    setIsEditingTitle(false);
    void persistCurrentRecord({
      customTitle: trimmed,
      title:
        trimmed ||
        deriveSessionTitle(
          segmentsRef.current,
          summaryMarkdownRef.current,
          sessionCreatedAtRef.current
        ),
    });
    showToast(trimmed ? '已更新標題' : '已恢復自動標題');
  }, [persistCurrentRecord, showToast, titleDraft]);

  const handleSelectHistoryRecord = useCallback(
    (rec: RecordingSessionRecord) => {
      abortActiveAsyncWork();
      sessionGenerationRef.current += 1;
      if (timerIntervalRef.current) {
        clearInterval(timerIntervalRef.current);
        timerIntervalRef.current = null;
      }
      ecoSeqRef.current = 0;
      ecoMetaMapRef.current.clear();
      failedEcoWavMapRef.current.clear();
      retryingEcoIdsRef.current.clear();
      isDemoSessionRef.current = false;
      setIsDemoSession(false);
      isImportingAudioRef.current = false;
      setIsImportingAudio(false);
      sessionIdRef.current = rec.id;
      setSessionId(rec.id);
      sessionCreatedAtRef.current = rec.createdAt;
      setSessionCreatedAt(rec.createdAt);

      const recMode = rec.transcriptionMode ?? 'live';
      const recInputLang = rec.inputLanguage ?? settingsRef.current.inputLanguage;
      const recTargetLang = rec.targetLanguage;
      sessionModeRef.current = recMode;
      setSessionMode(recMode);
      sessionInputLanguageRef.current = recInputLang;
      setSessionInputLanguage(recInputLang);
      sessionTargetLanguageRef.current = recTargetLang;
      setSessionTargetLanguage(recTargetLang);

      const restoredCustomTitle = rec.customTitle ?? '';
      customTitleRef.current = restoredCustomTitle;
      setCustomTitle(restoredCustomTitle);
      setIsEditingTitle(false);
      setTitleDraft('');

      const restoredCost = rec.estimatedCostUsd ?? 0;
      sessionCostUsdRef.current = restoredCost;
      setSessionCostUsd(restoredCost);

      const normalizedSegments = normalizeLoadedSegments(rec.segments).map((seg) =>
        seg.translationStatus === 'error' &&
        !seg.translationError &&
        !seg.translatedText.trim()
          ? { ...seg, translationError: '上次未完成翻譯，請點擊重試' }
          : seg
      );
      segmentsRef.current = normalizedSegments;
      setSegments(normalizedSegments);
      interimTextRef.current = '';
      setInterimText('');
      summaryMarkdownRef.current = rec.summaryMarkdown;
      setSummaryMarkdown(rec.summaryMarkdown);
      isSummarizingRef.current = false;
      setIsSummarizing(false);
      chatMessagesRef.current = rec.chatMessages;
      setChatMessages(rec.chatMessages);
      isAskingQuestionRef.current = false;
      setIsAskingQuestion(false);
      elapsedMsRef.current = rec.durationMs;
      accumulatedElapsedMsRef.current = rec.durationMs;
      recordingStartAtRef.current = 0;
      lastRenderedSecRef.current = Math.floor(rec.durationMs / 1000);
      setElapsedMs(rec.durationMs);
      lastRenderedRmsRef.current = 0;
      setAudioRms(0);
      latencyMetricsRef.current = rec.latencyMetrics;
      setLatencyMetrics(rec.latencyMetrics);
      setPendingEcoUtterances(0);
      setStatusNotice('');
      setRateLimitNotice('');
      setErrorBanner('');
      phaseRef.current = 'COMPLETED';
      setPhase('COMPLETED');
      setActiveTab(rec.summaryMarkdown ? 'summary' : 'transcript');
    },
    [abortActiveAsyncWork]
  );

  const handleCopyTranscript = useCallback(async () => {
    const validSegments = segmentsRef.current.filter((s) => !s.audioRetryPending);
    const text = validSegments
      .map((s) => {
        if (viewMode === 'verbatim') {
          return `[${s.formattedTime}] ${s.verbatimText}`;
        }
        if (viewMode === 'translation') {
          return `[${s.formattedTime}] ${s.translatedText || s.verbatimText}`;
        }
        return `[${s.formattedTime}] ${s.verbatimText}${
          s.translatedText ? `\n${s.translatedText}` : ''
        }`;
      })
      .join('\n\n');
    const copied = await copyTextToClipboard(text);
    const label =
      viewMode === 'verbatim'
        ? '已複製原音逐字稿'
        : viewMode === 'translation'
        ? '已複製譯文'
        : '已複製雙語逐字稿';
    showToast(copied ? label : '複製失敗，請手動選取文字複製');
  }, [showToast, viewMode]);

  const handleCopySummary = useCallback(async () => {
    const copied = await copyTextToClipboard(summaryMarkdownRef.current);
    showToast(copied ? '已複製重點總結' : '複製失敗，請手動選取文字複製');
  }, [showToast]);

  const handleChangeInputLanguage = useCallback(
    (nextMode: InputLanguageMode) => {
      const updated: AppSettings = {
        ...settingsRef.current,
        inputLanguage: nextMode,
      };
      settingsRef.current = updated;
      setSettings(updated);
      saveAppSettings(updated);
      if (
        phaseRef.current === 'IDLE' &&
        segmentsRef.current.length === 0 &&
        !summaryMarkdownRef.current
      ) {
        sessionInputLanguageRef.current = nextMode;
        setSessionInputLanguage(nextMode);
      }
    },
    []
  );

  const handleChangeTranscriptionMode = useCallback(
    (nextMode: TranscriptionMode) => {
      const updated: AppSettings = {
        ...settingsRef.current,
        transcriptionMode: nextMode,
      };
      settingsRef.current = updated;
      setSettings(updated);
      saveAppSettings(updated);
      if (
        phaseRef.current === 'IDLE' &&
        segmentsRef.current.length === 0 &&
        !summaryMarkdownRef.current
      ) {
        sessionModeRef.current = nextMode;
        setSessionMode(nextMode);
      }
      showToast(
        nextMode === 'eco'
          ? '已切換至「超省額度模式」（省 ~80% Token）'
          : '已切換至「極速逐字模式」'
      );
    },
    [showToast]
  );

  const handleToggleVadEnabled = useCallback(() => {
    const nextVad = !settingsRef.current.vadEnabled;
    const updated: AppSettings = {
      ...settingsRef.current,
      vadEnabled: nextVad,
    };
    settingsRef.current = updated;
    setSettings(updated);
    saveAppSettings(updated);
    showToast(
      nextVad ? '已開啟本地 VAD 靜音自動省流' : '已關閉 VAD（持續傳送完整音訊）'
    );
  }, [showToast]);

  const handleShareReport = useCallback(async () => {
    const outcome = await shareOrCopyReport(buildActiveRecordObject());
    if (outcome === 'copied') {
      showToast('已複製完整 Markdown 報告至剪貼簿');
    } else if (outcome === 'failed') {
      showToast('分享或複製失敗，請改用下載 Markdown');
    }
  }, [buildActiveRecordObject, showToast]);

  const handleDownloadMarkdown = useCallback(() => {
    downloadMarkdownFile(buildActiveRecordObject());
    showToast('已下載 Markdown 紀錄檔');
  }, [buildActiveRecordObject, showToast]);

  const handleCloseHistory = useCallback(() => {
    setIsHistoryOpen(false);
  }, []);

  const handleDeleteHistoryRecord = useCallback(
    async (id: string) => {
      await deleteSessionRecord(id);
      setHistoryRecords((prev) => prev.filter((r) => r.id !== id));
      if (
        id === sessionIdRef.current &&
        (segmentsRef.current.length > 0 || Boolean(summaryMarkdownRef.current))
      ) {
        resetSessionWorkspace();
      }
    },
    [resetSessionWorkspace]
  );

  const handleClearAllHistory = useCallback(async () => {
    await clearAllSessionRecords();
    await refreshHistory();
    resetSessionWorkspace();
    showToast('已清空本機歷史紀錄');
  }, [refreshHistory, resetSessionWorkspace, showToast]);

  const handleCloseSettings = useCallback(() => {
    setIsSettingsOpen(false);
  }, []);

  const handleSaveSettings = useCallback(
    (next: AppSettings) => {
      settingsRef.current = next;
      setSettings(next);
      saveAppSettings(next);
      if (
        phaseRef.current === 'IDLE' &&
        segmentsRef.current.length === 0 &&
        !summaryMarkdownRef.current
      ) {
        sessionModeRef.current = next.transcriptionMode;
        setSessionMode(next.transcriptionMode);
        sessionInputLanguageRef.current = next.inputLanguage;
        setSessionInputLanguage(next.inputLanguage);
        sessionTargetLanguageRef.current = next.targetLanguage;
        setSessionTargetLanguage(next.targetLanguage);
      }
      setErrorBanner('');
      showToast('設定已儲存於本機');
    },
    [showToast]
  );

  const renderLiveTelemetryChip = () => {
    if (phase === 'PAUSED') {
      return <span className="telemetry-chip is-paused">已暫停</span>;
    }
    if (statusNotice) {
      return <span className="telemetry-chip is-working">{statusNotice}</span>;
    }
    if (rateLimitNotice) {
      return <span className="telemetry-chip is-working">{rateLimitNotice}</span>;
    }
    if (sessionMode === 'eco') {
      return (
        <span className="telemetry-chip is-eco">
          <Leaf size={12} />
          {isVadSpeaking
            ? '省額度・收音中'
            : pendingEcoUtterances > 0
            ? `${getGeminiModelDisplayName(FAST_TEXT_MODEL)} 轉譯中`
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
            <span
              className={`brand-dot ${
                phase === 'CONNECTING' || phase === 'RECORDING' ? 'is-recording' : ''
              }`}
            />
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
            disabled={isRecordingActive || isImportingAudio}
            onClick={() => {
              setIsHistoryOpen(true);
              void refreshHistory();
            }}
          >
            <Clock size={15} />
            <span>紀錄 ({historyRecords.length})</span>
          </button>

          <button
            id="btn-open-settings"
            type="button"
            className="icon-btn has-badge"
            disabled={isRecordingActive || isImportingAudio}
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

          {!isRecordingActive && rateLimitNotice ? (
            <span className="telemetry-chip is-working">{rateLimitNotice}</span>
          ) : phase === 'FINALIZING' ? (
            <span className="telemetry-chip is-working">
              <Zap size={12} />
              {statusNotice || `${(finalizingTickMs / 1000).toFixed(1)}s 收尾中`}
            </span>
          ) : null}

          {phase === 'COMPLETED' &&
            !rateLimitNotice &&
            latencyMetrics?.stopToCompleteMs !== undefined && (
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
              }${
                sessionCostUsd > 0
                  ? ` / 本次預估 ${formatUsd(sessionCostUsd, 'full')} USD`
                  : ''
              }`}
            >
              <Zap size={12} />
              {(latencyMetrics.stopToCompleteMs / 1000).toFixed(1)}s 完成
              {latencyMetrics.vadSavedPercent !== undefined &&
                latencyMetrics.vadSavedPercent > 0 &&
                ` · 省流 ${latencyMetrics.vadSavedPercent}%`}
              {sessionCostUsd > 0 && ` · ${formatUsd(sessionCostUsd, 'pill')}`}
            </span>
          )}

          {isRecordingActive && renderLiveTelemetryChip()}
        </nav>
      )}

      {hasContent && !isRecordingActive && !isImportingAudio && (
        <div className="session-title-bar">
          {isEditingTitle ? (
            <form
              className="session-title-form"
              onSubmit={(e) => {
                e.preventDefault();
                handleSaveSessionTitle();
              }}
            >
              <input
                id="input-session-title"
                type="text"
                className="session-title-input"
                value={titleDraft}
                maxLength={60}
                placeholder="輸入自訂標題（留空恢復自動標題）"
                autoFocus
                onChange={(e) => setTitleDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') {
                    setIsEditingTitle(false);
                  }
                }}
              />
              <button
                id="btn-save-session-title"
                type="submit"
                className="session-title-btn"
                aria-label="儲存標題"
              >
                <Check size={14} />
              </button>
            </form>
          ) : (
            <button
              id="btn-edit-session-title"
              type="button"
              className="session-title-btn"
              onClick={() => {
                setTitleDraft(
                  customTitle ||
                    deriveSessionTitle(segments, summaryMarkdown, sessionCreatedAt)
                );
                setIsEditingTitle(true);
              }}
              title="點擊編輯筆記標題"
            >
              <span className="session-title-text">
                {customTitle ||
                  deriveSessionTitle(segments, summaryMarkdown, sessionCreatedAt)}
              </span>
              <Pencil size={12} aria-hidden="true" />
            </button>
          )}
        </div>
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

      {isPwaUpdateAvailable && (
        <div className="alert-bar is-update" role="status">
          <span>偵測到 FlashNote 新版本，完成目前筆記後即可套用更新。</span>
          <button
            id="btn-apply-pwa-update"
            type="button"
            className="alert-action-btn"
            disabled={
              isRecordingActive ||
              isImportingAudio ||
              phase === 'FINALIZING' ||
              isSummarizing ||
              isAskingQuestion
            }
            onClick={() => pwaUpdateGuard.applyPendingUpdate()}
          >
            立即更新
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
                ? `目前為「超省額度模式」：本地 VAD 偵測停頓斷句並跳過靜音，由 ${getGeminiModelDisplayName(FAST_TEXT_MODEL)} 一次完成逐字稿與繁中翻譯（省 ~80% 額度），停止後由 ${getGeminiModelDisplayName(SUMMARY_AND_QA_MODEL)} 串流重點摘要。`
                : `直連 ${getGeminiModelDisplayName(LIVE_TRANSCRIBE_MODEL)} 與本地 VAD 靜音省流引擎，邊講邊產出原音逐字稿與繁體中文翻譯；按下停止即由 ${getGeminiModelDisplayName(SUMMARY_AND_QA_MODEL)} 串流重點摘要與追問。`}
            </p>
            <div className="spec-row">
              <span className="spec-tag">
                {settings.transcriptionMode === 'eco'
                  ? `🌱 ${getGeminiModelDisplayName(FAST_TEXT_MODEL)} 合併轉譯 (省 ~80%)`
                  : '⚡ Live 逐字串流'}
              </span>
              <span className="spec-tag">🛡️ 本地 VAD 靜音省流</span>
              <span className="spec-tag">同步繁體中文對照</span>
            </div>
            <button
              id="btn-import-audio-empty"
              type="button"
              className="secondary-pill-btn"
              onClick={() => {
                const input = document.getElementById(
                  'input-import-audio'
                ) as HTMLInputElement | null;
                input?.click();
              }}
            >
              <Upload size={13} />
              匯入音檔轉錄（MP3 / M4A / WAV）
            </button>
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
            key={sessionId}
            segments={segments}
            interimText={interimText}
            phase={phase}
            targetLanguage={sessionTargetLanguage}
            transcriptionMode={sessionMode}
            vadEnabled={settings.vadEnabled}
            isVadSpeaking={isVadSpeaking}
            pendingEcoUtterances={pendingEcoUtterances}
            viewMode={viewMode}
            onChangeViewMode={setViewMode}
            onRetryTranslation={handleRetryTranslation}
            onRetryAllFailed={handleRetryAllFailedTranslations}
            onCopyTranscript={handleCopyTranscript}
          />
        ) : (
          <SummaryAndChatPanel
            key={sessionId}
            summaryMarkdown={summaryMarkdown}
            isSummarizing={isSummarizing}
            canRegenerateSummary={
              segments.length > 0 && phase === 'COMPLETED' && !isDemoSession
            }
            hasTranscript={
              segments.some(
                (s) => !s.audioRetryPending && s.verbatimText.trim().length > 0
              ) || Boolean(summaryMarkdown)
            }
            onRegenerateSummary={handleRegenerateSummary}
            onCancelSummary={handleCancelSummary}
            onCopySummary={handleCopySummary}
            chatMessages={chatMessages}
            isAskingQuestion={isAskingQuestion}
            onAskQuestion={handleAskQuestion}
            onCancelQuestion={handleCancelQuestion}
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
        isImportingAudio={isImportingAudio}
        onChangeInputLanguage={handleChangeInputLanguage}
        onChangeTranscriptionMode={handleChangeTranscriptionMode}
        onToggleVadEnabled={handleToggleVadEnabled}
        onStartRecording={handleStartRecording}
        onCancelConnecting={handleCancelConnecting}
        onPauseRecording={isDemoSession ? undefined : handlePauseRecording}
        onResumeRecording={isDemoSession ? undefined : handleResumeRecording}
        onStopRecording={handleStopRecording}
        onNewSession={resetSessionWorkspace}
        onImportAudioFile={handleImportAudioFile}
        onCancelImport={handleCancelImport}
        onShareReport={handleShareReport}
        onDownloadMarkdown={handleDownloadMarkdown}
      />

      {isSettingsOpen && (
        <SettingsModal
          isOpen={isSettingsOpen}
          settings={settings}
          onSave={handleSaveSettings}
          onClose={handleCloseSettings}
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
        onClose={handleCloseHistory}
        onSelectRecord={handleSelectHistoryRecord}
        onDeleteRecord={handleDeleteHistoryRecord}
        onClearAll={handleClearAllHistory}
      />
    </div>
  );
};

export default App;
