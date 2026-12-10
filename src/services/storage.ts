import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { AppSettings, RecordingSessionRecord } from '../types/recording';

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

const LECTURE_DEFAULT_MIGRATED_KEY = 'flashnote_default_lecture_migrated_v2';

export const DEFAULT_SETTINGS: AppSettings = {
  apiKey: '',
  inputLanguage: 'en-US',
  targetLanguage: '繁體中文',
  defaultTemplate: 'lecture',
  customVocabulary: '',
  transcriptionMode: 'live',
  vadEnabled: true,
};

export function loadAppSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      localStorage.setItem(LECTURE_DEFAULT_MIGRATED_KEY, '1');
      return { ...DEFAULT_SETTINGS };
    }
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const alreadyMigrated = localStorage.getItem(LECTURE_DEFAULT_MIGRATED_KEY) === '1';
    const validInputLang =
      parsed.inputLanguage === 'en-US' ||
      parsed.inputLanguage === 'de-DE' ||
      parsed.inputLanguage === 'en-de' ||
      parsed.inputLanguage === 'auto'
        ? parsed.inputLanguage
        : 'en-US';
    const validMode = parsed.transcriptionMode === 'eco' ? 'eco' : 'live';

    const nextSettings: AppSettings = {
      apiKey: typeof parsed.apiKey === 'string' ? parsed.apiKey : '',
      inputLanguage: validInputLang,
      targetLanguage: parsed.targetLanguage ?? '繁體中文',
      defaultTemplate: alreadyMigrated
        ? parsed.defaultTemplate ?? 'lecture'
        : 'lecture',
      customVocabulary:
        typeof parsed.customVocabulary === 'string' ? parsed.customVocabulary : '',
      transcriptionMode: validMode,
      vadEnabled: typeof parsed.vadEnabled === 'boolean' ? parsed.vadEnabled : true,
    };
    if (!alreadyMigrated) {
      localStorage.setItem(LECTURE_DEFAULT_MIGRATED_KEY, '1');
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(nextSettings));
    }
    return nextSettings;
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveAppSettings(settings: AppSettings): void {
  localStorage.setItem(LECTURE_DEFAULT_MIGRATED_KEY, '1');
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
}
