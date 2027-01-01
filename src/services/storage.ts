import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import { DEFAULT_ENV_GEMINI_API_KEY } from '../config/geminiConfig';
import {
  isValidAudioCaptureProfile,
  isValidInputLanguageMode,
  type AppSettings,
  type RecordingSessionRecord,
  type TranscriptSegment,
} from '../types/recording';

const DB_NAME = 'flashnote-gemini-db';
const DB_VERSION = 1;
const STORE_SESSIONS = 'sessions';
const SETTINGS_STORAGE_KEY = 'flashnote_app_settings_v1';

interface FlashNoteDB extends DBSchema {
  sessions: {
    key: string;
    value: RecordingSessionRecord;
    indexes: { 'by-created': number };
  };
}

let dbPromise: Promise<IDBPDatabase<FlashNoteDB>> | null = null;

function getDb(): Promise<IDBPDatabase<FlashNoteDB>> {
  if (!dbPromise) {
    dbPromise = openDB<FlashNoteDB>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains(STORE_SESSIONS)) {
          const store = db.createObjectStore(STORE_SESSIONS, { keyPath: 'id' });
          store.createIndex('by-created', 'createdAt');
        }
      },
    });
  }
  return dbPromise;
}

/** Resets cached DB handle (used in isolated unit tests). */
export function resetDbConnectionForTests(): void {
  dbPromise = null;
}

export function normalizeLoadedSegments(
  segments: TranscriptSegment[]
): TranscriptSegment[] {
  return segments.map((seg) =>
    seg.translationStatus === 'pending' ||
    seg.translationStatus === 'retrying' ||
    (seg.translationStatus === 'done' && !seg.translatedText.trim())
      ? { ...seg, translationStatus: 'error', retryInfo: undefined }
      : seg
  );
}

export async function saveSessionRecord(record: RecordingSessionRecord): Promise<void> {
  const db = await getDb();
  await db.put(STORE_SESSIONS, record);
}

export async function listSessionRecords(): Promise<RecordingSessionRecord[]> {
  const db = await getDb();
  const all = await db.getAllFromIndex(STORE_SESSIONS, 'by-created');
  return all.reverse(); // Newest first
}

export async function deleteSessionRecord(id: string): Promise<void> {
  const db = await getDb();
  await db.delete(STORE_SESSIONS, id);
}

export async function clearAllSessionRecords(): Promise<void> {
  const db = await getDb();
  await db.clear(STORE_SESSIONS);
}

export const DEFAULT_SETTINGS: AppSettings = {
  apiKey: DEFAULT_ENV_GEMINI_API_KEY,
  inputLanguage: 'en-US',
  targetLanguage: '繁體中文',
  customVocabulary: '',
  transcriptionMode: 'live',
  vadEnabled: true,
  apiRateTier: 'auto',
  audioCaptureProfile: 'standard',
};

export function loadAppSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      return { ...DEFAULT_SETTINGS };
    }
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const validInputLang = isValidInputLanguageMode(parsed.inputLanguage)
      ? parsed.inputLanguage
      : 'en-US';
    const validMode = parsed.transcriptionMode === 'eco' ? 'eco' : 'live';
    const validRateTier = parsed.apiRateTier === 'paid' ? 'paid' : 'auto';
    const validCaptureProfile = isValidAudioCaptureProfile(
      parsed.audioCaptureProfile
    )
      ? parsed.audioCaptureProfile
      : 'standard';

    return {
      apiKey:
        typeof parsed.apiKey === 'string' && parsed.apiKey.trim()
          ? parsed.apiKey
          : DEFAULT_ENV_GEMINI_API_KEY,
      inputLanguage: validInputLang,
      targetLanguage: parsed.targetLanguage ?? '繁體中文',
      customVocabulary:
        typeof parsed.customVocabulary === 'string' ? parsed.customVocabulary : '',
      transcriptionMode: validMode,
      vadEnabled: typeof parsed.vadEnabled === 'boolean' ? parsed.vadEnabled : true,
      apiRateTier: validRateTier,
      audioCaptureProfile: validCaptureProfile,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveAppSettings(settings: AppSettings): void {
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
}
