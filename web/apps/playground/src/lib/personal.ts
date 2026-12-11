/**
 * The personal store, through `obadh.personal`: how it was read at start, how large it is, and
 * export, import and forget. `start()` keeps it in IndexedDB.
 */
import type { Obadh, PersonalEvent, PersonalLoad } from 'obadh-engine';
import { get, writable } from 'svelte/store';
import { client } from './engine';
import { onLearned } from './writing';

export type Notice =
  | { kind: 'imported' }
  | { kind: 'importFailed'; status: string }
  | { kind: 'forgotten' }
  | { kind: 'forgottenElsewhere' }
  | { kind: 'saveFailed'; reason: string }
  | { kind: 'storageFull' };

export interface PersonalState {
  load: PersonalLoad | null;
  /** The store's size in bytes, as `export()` gives it. */
  size: number | null;
  notice: Notice | null;
  /** The question waiting for an answer: both forget and import replace what the store holds. */
  confirming: 'forget' | 'import' | null;
  /** The file an import waits on. */
  file: File | null;
  busy: boolean;
}

export const personal = writable<PersonalState>({
  load: null,
  size: null,
  notice: null,
  confirming: null,
  file: null,
  busy: false,
});

let current: Obadh | null = null;
let forgetting = false;
let sizeTimer: ReturnType<typeof setTimeout> | null = null;
let stopListening: (() => void) | null = null;

async function measure() {
  const obadh = current;
  if (!obadh) return;
  try {
    const bytes = await obadh.personal.export();
    if (obadh === current) personal.update((s) => ({ ...s, size: bytes.length }));
  } catch {
    // The engine stopped; the status line says so.
  }
}

/** Measures again a little after learning, once the store has taken the word. */
function measureSoon() {
  if (sizeTimer) clearTimeout(sizeTimer);
  sizeTimer = setTimeout(() => void measure(), 1500);
}

function isQuota(error: Error): boolean {
  const cause = (error as Error & { cause?: unknown }).cause;
  return error.name === 'QuotaExceededError' || (cause instanceof DOMException && cause.name === 'QuotaExceededError');
}

client.subscribe((obadh) => {
  stopListening?.();
  stopListening = null;
  current = obadh;
  if (!obadh) return;

  const listener = (e: Event) => {
    const detail = (e as CustomEvent<PersonalEvent>).detail;
    if (detail.cleared) {
      personal.update((s) => ({ ...s, notice: { kind: forgetting ? 'forgotten' : 'forgottenElsewhere' } }));
      void measure();
    }
    if (detail.storageError) {
      const error = detail.storageError;
      personal.update((s) => ({
        ...s,
        notice: isQuota(error) ? { kind: 'storageFull' } : { kind: 'saveFailed', reason: error.message },
      }));
    }
  };
  obadh.addEventListener('personal', listener);
  stopListening = () => obadh.removeEventListener('personal', listener);

  void obadh.personal.loaded().then((load) => {
    if (obadh !== current) return;
    personal.update((s) => ({ ...s, load }));
    void measure();
  });
});

onLearned(measureSoon);

// ------------------------------------------------------------------------------- intents

/** Saves the store's bytes as a file. */
export async function exportStore(): Promise<void> {
  if (!current) return;
  const bytes = await current.personal.export();
  const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type: 'application/octet-stream' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `obadh-personal-${new Date().toISOString().slice(0, 10)}.bin`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Picks a file from `exportStore()` to import, and asks before it replaces the store. */
export function chooseImport(file: File): void {
  personal.update((s) => ({ ...s, confirming: 'import', file, notice: null }));
}

/** Replaces the store with the chosen file. */
export async function importStore(): Promise<void> {
  const file = get(personal).file;
  if (!current || !file) return;
  personal.update((s) => ({ ...s, confirming: null, file: null, busy: true, notice: null }));
  try {
    await current.personal.import(new Uint8Array(await file.arrayBuffer()));
    personal.update((s) => ({ ...s, notice: { kind: 'imported' } }));
    void measure();
  } catch (error) {
    personal.update((s) => ({
      ...s,
      notice: { kind: 'importFailed', status: error instanceof Error ? error.name : String(error) },
    }));
  } finally {
    personal.update((s) => ({ ...s, busy: false }));
  }
}

/** Asks before forgetting. */
export function askToForget(): void {
  personal.update((s) => ({ ...s, confirming: 'forget', file: null, notice: null }));
}

/** Takes the question back: the store stays as it is. */
export function keepStore(): void {
  personal.update((s) => ({ ...s, confirming: null, file: null }));
}

/** Forgets everything, here and in every tab of the site. */
export async function forgetStore(): Promise<void> {
  if (!current) return;
  forgetting = true;
  personal.update((s) => ({ ...s, confirming: null, busy: true }));
  try {
    await current.personal.forget();
    personal.update((s) => ({ ...s, notice: { kind: 'forgotten' } }));
  } catch (error) {
    personal.update((s) => ({
      ...s,
      notice: { kind: 'saveFailed', reason: error instanceof Error ? error.message : String(error) },
    }));
  } finally {
    forgetting = false;
    personal.update((s) => ({ ...s, busy: false }));
    void measure();
  }
}
