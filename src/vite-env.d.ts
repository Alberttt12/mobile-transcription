/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_GEMINI_LIVE_TRANSCRIBE_MODEL?: string;
  readonly VITE_GEMINI_BATCH_TRANSCRIBE_MODEL?: string;
  readonly VITE_GEMINI_FAST_MODEL?: string;
  readonly VITE_GEMINI_SUMMARY_MODEL?: string;
  readonly VITE_GEMINI_API_VERSION?: string;
  readonly VITE_GEMINI_API_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
