/**
 * The engine, through the `obadh-engine` package and nothing else: where the model set comes from, the
 * start, each tier's download and activation, cancel and retry. Views read the `engine` store and
 * call the intents at the bottom; the running client is in `client` for the writer and the
 * personal store.
 */
import {
  DownloadError,
  IntegrityError,
  ObadhError,
  start,
  type ActiveParts,
  type FileName,
  type Manifest,
  type Mode,
  type Obadh,
  type PartsEvent,
  type Progress,
} from 'obadh-engine';
import { checkManifest, defaultManifest } from 'obadh-engine/models';
import { get, writable } from 'svelte/store';

export type TierId = 1 | 2;

/** Where a tier is. `held` waits for the reader to ask for it (the browser asked to save data). */
export type TierPhase = 'queued' | 'held' | 'downloading' | 'opening' | 'ready' | 'cancelled' | 'failed';

/** Why something did not load, kept as data so the copy can say it in words. */
export type Problem =
  | { kind: 'http'; file: string; status: number }
  | { kind: 'network'; file: string }
  | { kind: 'integrity'; file: string; expected: string; actual: string }
  | { kind: 'part'; file: string; status: string }
  | { kind: 'other'; message: string };

export interface FileState {
  name: FileName;
  tier: TierId;
  size: number;
  sha256: string;
  url: string;
  loaded: number;
  /** Read from the library's cache rather than downloaded; `null` until its tier is in use. */
  fromBrowser: boolean | null;
}

export interface TierState {
  id: TierId;
  phase: TierPhase;
  total: number;
  loaded: number;
  problem: Problem | null;
  /** Milliseconds from the start of the island to the tier being in use. */
  readyMs: number | null;
}

export type Source =
  | { kind: 'manifest'; url: string }
  | { kind: 'default' }
  | { kind: 'none'; why: 'unpublished' | 'insecure' }
  | { kind: 'none'; why: 'manifest'; url: string; reason: string };

export interface EngineState {
  phase: 'starting' | 'running' | 'unsupported' | 'startFailed' | 'stopped';
  /** What stopped it, for `startFailed` and `stopped`. */
  reason: string | null;
  source: Source;
  mode: Mode | null;
  files: FileState[];
  tiers: TierState[];
  tier: 0 | 1 | 2;
  parts: ActiveParts | null;
  fingerprint: bigint | null;
  offline: boolean;
  /** The files downloaded on this visit will not fit in this origin's storage, so they are not kept. */
  storageShort: boolean;
  /** Milliseconds from the start of the island to the preview working. */
  previewMs: number | null;
}

/** The model list VITE_OBADH_MODELS names, made absolute against the page (the dev server's is `/models/manifest.json`). */
const MANIFEST_URL: string | undefined = import.meta.env.VITE_OBADH_MODELS
  ? new URL(import.meta.env.VITE_OBADH_MODELS, location.href).href
  : undefined;

function initial(): EngineState {
  return {
    phase: 'starting',
    reason: null,
    source: { kind: 'default' },
    mode: null,
    files: [],
    tiers: [],
    tier: 0,
    parts: null,
    fingerprint: null,
    offline: typeof navigator !== 'undefined' && navigator.onLine === false,
    storageShort: false,
    previewMs: null,
  };
}

export const engine = writable<EngineState>(initial());

/** The running engine, or `null` while there is none. */
export const client = writable<Obadh | null>(null);

/** One clock for every timing on the page: the moment the island started. */
export const startedAt = performance.now();

let running: Obadh | null = null;
let downloads: AbortController | null = null;
let boots = 0;
let bootedAt = 0;
let detach: (() => void)[] = [];

// ------------------------------------------------------------------------------- support

/** A 30-byte module that uses one SIMD instruction: it validates only where SIMD is supported. */
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11,
]);

function supported(): boolean {
  return typeof WebAssembly === 'object' && WebAssembly.validate(SIMD_PROBE);
}

// ------------------------------------------------------------------------------- model set

async function resolveSource(): Promise<{ source: Source; manifest: Manifest | null }> {
  if (MANIFEST_URL) {
    if (!isSecureContext) return { source: { kind: 'none', why: 'insecure' }, manifest: null };
    try {
      const response = await fetch(MANIFEST_URL, {
        credentials: 'omit',
        cache: 'no-store',
        signal: AbortSignal.timeout(15_000),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const listed = (await response.json()) as Manifest;
      // A model list may name its files relative to itself.
      const manifest: Manifest = {
        files: listed.files.map((file) => ({ ...file, url: new URL(file.url, MANIFEST_URL).href })),
      };
      checkManifest(manifest);
      return { source: { kind: 'manifest', url: MANIFEST_URL }, manifest };
    } catch (error) {
      return {
        source: { kind: 'none', why: 'manifest', url: MANIFEST_URL, reason: messageOf(error) },
        manifest: null,
      };
    }
  }
  if (!defaultManifest) return { source: { kind: 'none', why: 'unpublished' }, manifest: null };
  if (!isSecureContext) return { source: { kind: 'none', why: 'insecure' }, manifest: null };
  return { source: { kind: 'default' }, manifest: defaultManifest };
}

// ------------------------------------------------------------------------------- start

async function boot(): Promise<void> {
  const boot = ++boots;
  bootedAt = performance.now();
  engine.set(initial());

  if (!supported()) {
    engine.update((s) => ({ ...s, phase: 'unsupported' }));
    return;
  }

  const { source, manifest } = await resolveSource();
  if (boot !== boots) return;

  const files: FileState[] = (manifest?.files ?? []).map((f) => ({
    name: f.name,
    tier: f.tier,
    size: f.size,
    sha256: f.sha256,
    url: f.url,
    loaded: 0,
    fromBrowser: null,
  }));
  const saveData =
    (navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData === true;
  const tiers: TierState[] = ([1, 2] as const)
    .filter((id) => files.some((f) => f.tier === id))
    .map((id) => ({
      id,
      phase: id === 2 && saveData ? 'held' : 'queued',
      total: files.filter((f) => f.tier === id).reduce((sum, f) => sum + f.size, 0),
      loaded: 0,
      problem: null,
      readyMs: null,
    }));
  if (tiers[0]?.id === 1) tiers[0].phase = 'downloading';
  engine.update((s) => ({ ...s, source, files, tiers }));

  // How much this origin may still store, read before anything is downloaded.
  const room = navigator.storage?.estimate
    ? navigator.storage
        .estimate()
        .then((e) => (e.quota ?? Infinity) - (e.usage ?? 0))
        .catch(() => Infinity)
    : Promise.resolve(Infinity);

  downloads = new AbortController();
  let obadh: Obadh;
  try {
    obadh = await start({
      models: manifest ?? false,
      signal: downloads.signal,
      fullModel: saveData ? 'later' : 'auto',
      wordEmoji: true,
    });
  } catch (error) {
    if (boot !== boots) return;
    const compile = error instanceof WebAssembly.CompileError;
    engine.update((s) => ({
      ...s,
      phase: compile ? 'unsupported' : 'startFailed',
      reason: messageOf(error),
      tiers: [],
    }));
    return;
  }
  if (boot !== boots) {
    void obadh.dispose();
    return;
  }

  running = obadh;
  engine.update((s) => ({
    ...s,
    phase: 'running',
    mode: obadh.mode,
    previewMs: performance.now() - startedAt,
  }));

  const on = <T>(type: string, f: (detail: T) => void) => {
    const listener = (e: Event) => f((e as CustomEvent<T>).detail);
    obadh.addEventListener(type, listener);
    detach.push(() => obadh.removeEventListener(type, listener));
  };
  on<Progress>('progress', (p) => progressed(p));
  on<PartsEvent>('parts', (p) => void tierSettled(obadh, p, room));
  on<Error>('failure', (error) =>
    engine.update((s) => ({ ...s, phase: 'stopped', reason: messageOf(error) })),
  );
  const online = () => engine.update((s) => ({ ...s, offline: !navigator.onLine }));
  addEventListener('online', online);
  addEventListener('offline', online);
  detach.push(() => {
    removeEventListener('online', online);
    removeEventListener('offline', online);
  });

  client.set(obadh);
}

function progressed({ file, loaded }: Progress): void {
  engine.update((s) => {
    const files = s.files.map((f) => (f.name === file ? { ...f, loaded } : f));
    const tiers = s.tiers.map((t) => {
      const own = files.filter((f) => f.tier === t.id);
      // A tier that settled stays settled: a file still arriving does not reopen it.
      if (!own.some((f) => f.name === file) || !['queued', 'downloading', 'opening'].includes(t.phase)) return t;
      const sum = own.reduce((total, f) => total + f.loaded, 0);
      return { ...t, loaded: sum, phase: sum >= t.total ? ('opening' as const) : ('downloading' as const) };
    });
    return { ...s, files, tiers };
  });
}

async function tierSettled(obadh: Obadh, event: PartsEvent, room: Promise<number>): Promise<void> {
  const readyMs = performance.now() - startedAt;
  if (event.activated) {
    engine.update((s) => ({
      ...s,
      // A file fetched on this visit has a resource timing entry; one read from the cache has none.
      files: s.files.map((f) =>
        f.tier === event.tier
          ? {
              ...f,
              loaded: f.size,
              fromBrowser: !performance
                .getEntriesByName(f.url)
                .some((entry) => entry.startTime >= bootedAt),
            }
          : f,
      ),
      tier: obadh.tier,
      parts: obadh.parts,
      fingerprint: obadh.fingerprint,
      tiers: s.tiers.map((t) =>
        t.id === event.tier
          ? { ...t, phase: 'ready', loaded: t.total, readyMs }
          : // The language model starts downloading as soon as the lexicon is in use.
            t.id === 2 && event.tier === 1 && t.phase === 'queued'
            ? { ...t, phase: 'downloading' }
            : t,
      ),
    }));
    // A download that does not fit in the origin's storage is used but not kept.
    const fetched = get(engine)
      .files.filter((f) => f.fromBrowser === false)
      .reduce((sum, f) => sum + f.size, 0);
    if (fetched > 0 && (await room) < fetched) engine.update((s) => ({ ...s, storageShort: true }));
    return;
  }
  const error = event.error;
  const cancelled = error?.name === 'AbortError';
  engine.update((s) => ({
    ...s,
    tiers: s.tiers.map((t) =>
      t.id === event.tier && t.phase !== 'ready'
        ? { ...t, phase: cancelled ? 'cancelled' : 'failed', problem: cancelled ? null : problemOf(error) }
        : t,
    ),
  }));
}

function problemOf(error: Error | null): Problem {
  if (error instanceof DownloadError) {
    return error.httpStatus === null
      ? { kind: 'network', file: error.file }
      : { kind: 'http', file: error.file, status: error.httpStatus };
  }
  if (error instanceof IntegrityError) {
    return { kind: 'integrity', file: error.file, expected: error.expected, actual: error.actual };
  }
  if (error instanceof ObadhError) {
    // The library names the file at the start of the message of a part that did not open.
    const file = /^(\S+) did not load/.exec(error.message)?.[1];
    if (file) return { kind: 'part', file, status: error.name };
  }
  return { kind: 'other', message: messageOf(error) };
}

function messageOf(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

async function stop(): Promise<void> {
  boots++;
  downloads?.abort(new DOMException('the engine was restarted', 'AbortError'));
  for (const f of detach.splice(0)) f();
  client.set(null);
  const old = running;
  running = null;
  await old?.dispose().catch(() => undefined);
}

// ------------------------------------------------------------------------------- intents

/** Starts the engine once, when the island mounts. */
export function startEngine(): void {
  if (boots === 0) void boot();
}

/** Stops the model downloads. The tiers in use stay in use. */
export function cancelDownloads(): void {
  downloads?.abort(new DOMException('the download was cancelled', 'AbortError'));
}

/** Starts again from nothing: the files already verified come back from the cache. */
export async function restart(): Promise<void> {
  await stop();
  await boot();
}

/** Starts the language model download that waits for the reader. */
export function loadLanguageModel(): void {
  running?.loadFullModel();
  engine.update((s) => ({
    ...s,
    tiers: s.tiers.map((t) => (t.id === 2 && t.phase === 'held' ? { ...t, phase: 'queued' } : t)),
  }));
}
