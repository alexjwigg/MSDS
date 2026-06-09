/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_LIVE_EXTRACT?: string;
  readonly VITE_ANTHROPIC_API_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
