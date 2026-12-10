/// <reference types="svelte" />
/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** The model list the page reads; unset, the library's pinned set. */
  readonly VITE_OBADH_MODELS?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
